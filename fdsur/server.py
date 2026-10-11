import time
from typing import List, Tuple

import numpy as np

from .framework import Server, SyncDataManager, default_parameters, logger

from .utils import Actions, FedsurPackage


class FedsurServer(Server):
    """
    mutation_rate: 0.6
    min_clients: 2
    expected_clients: 0
    max_offspring: 100
    enable_offspring: true
    registration_grace: 0.5
    personalized_offspring: false
    similarity_topk: 4
    similarity_min_correlation: 0.0
    random_seed: -1
    """

    def __init__(self, **kwargs):
        super().__init__()

        self.mutation_rate = float(kwargs['mutation_rate'])
        self.min_clients = int(kwargs['min_clients'])
        self.expected_clients = int(kwargs['expected_clients'])
        self.max_offspring = int(kwargs['max_offspring'])
        self.enable_offspring = bool(kwargs['enable_offspring'])
        self.registration_grace = float(kwargs['registration_grace'])
        self.personalized_offspring = bool(kwargs['personalized_offspring'])
        self.similarity_topk = int(kwargs['similarity_topk'])
        self.similarity_min_correlation = float(kwargs['similarity_min_correlation'])
        self.random_seed = int(kwargs['random_seed'])

        if self.min_clients < 1:
            raise ValueError('min_clients must be at least 1')
        if self.expected_clients < 0:
            raise ValueError('expected_clients must be non-negative')
        if self.similarity_topk < 1:
            raise ValueError('similarity_topk must be at least 1')
        if not -1.0 <= self.similarity_min_correlation <= 1.0:
            raise ValueError('similarity_min_correlation must be within [-1, 1]')
        if self.random_seed < -1:
            raise ValueError('random_seed must be -1 or non-negative')

        self._rng = (
            np.random
            if self.random_seed < 0
            else np.random.RandomState(self.random_seed)
        )

        self.clients_data = SyncDataManager()
        self.client_keys: dict[int, np.ndarray] = {}
        self.decrypted_keys: dict[int, np.ndarray] = {}
        self.current_offspring: list[np.ndarray] | None = None
        self.current_offspring_by_client: dict[int, list[np.ndarray] | None] = {}
        self._completed_versions: set[int] = set()
        self.round_count = 0
        self.dim: int | None = None
        self._client_dims: dict[int, int] = {}
        self._last_join_time = time.monotonic()

    def _add_client(self, client_id):
        super()._add_client(client_id)
        self._last_join_time = time.monotonic()

    def _del_client(self, client_id):
        if client_id not in self._active_clients:
            logger.warning(f'Ignoring quit from unregistered client {client_id}')
            return
        super()._del_client(client_id)

    def handle_request(self, pkg: FedsurPackage):
        action_map = {
            Actions.PUSH_INIT: self._handle_init,
            Actions.PUSH_UPDATE: self._handle_update,
            Actions.PULL_UPDATE: self._handle_pull_update,
        }
        action = action_map.get(pkg.action)
        if action is None:
            raise ValueError(f'Unknown FEDSUR action: {pkg.action}')
        return action(pkg)

    def _handle_init(self, pkg: FedsurPackage):
        data = pkg.data if isinstance(pkg.data, dict) else {}
        if 'dim' not in data:
            raise ValueError(f'Client {pkg.cid} did not provide its dimension')

        client_dim = int(data['dim'])
        if self.dim is None:
            self.dim = client_dim
        elif self.dim != client_dim:
            raise ValueError(
                f'FEDSUR requires a shared decision dimension; '
                f'expected {self.dim}, got {client_dim} from client {pkg.cid}'
            )
        self._client_dims[pkg.cid] = client_dim
        logger.debug(f'Client {pkg.cid} initialized with dimension {client_dim}')
        return {'status': 'ok'}

    def _handle_update(self, pkg: FedsurPackage):
        data = pkg.data if isinstance(pkg.data, dict) else {}
        if 'encrypted_data' not in data:
            raise ValueError(f'Client {pkg.cid} update V{pkg.version} has no encrypted_data')
        if pkg.cid not in self._client_dims:
            raise RuntimeError(f'Client {pkg.cid} pushed an update before initialization')

        encrypted_key = data.get('encrypted_key')
        if encrypted_key is not None:
            self.client_keys[pkg.cid] = np.asarray(encrypted_key)

        self.clients_data.update_src(
            cid=pkg.cid,
            version=int(pkg.version),
            data=pkg,
        )
        logger.debug(
            f"Received client {pkg.cid} update V{pkg.version}, "
            f"fitness={float(data.get('fitness', np.inf)):.6f}"
        )
        return {'status': 'ok', 'version': int(pkg.version)}

    def _handle_pull_update(self, pkg: FedsurPackage):
        result_cid = int(pkg.cid) if self.personalized_offspring else 0
        return self.clients_data.get_res(cid=result_cid, version=int(pkg.version))

    def aggregate(self):
        version = self.clients_data.available_src_ver
        if not self._ready_to_aggregate(version):
            return
        self._perform_synchronous_aggregation(version)

    def _ready_to_aggregate(self, version: int) -> bool:
        if version < 0 or version in self._completed_versions:
            return False

        if self.expected_clients > 0:
            target_clients = self.expected_clients
            if self.num_clients != target_clients:
                return False
        else:
            if time.monotonic() - self._last_join_time < self.registration_grace:
                return False
            target_clients = self.num_clients

        if target_clients < self.min_clients:
            return False
        if len(self._client_dims) < target_clients:
            return False
        if self.clients_data.num_clients < target_clients:
            return False
        return all(
            self.clients_data.get_src(cid=cid, version=version) is not None
            for cid in self.sorted_ids
        )

    def _perform_synchronous_aggregation(self, version: int):
        logger.info(f'Starting synchronous evolutionary aggregation V{version}')
        self._decrypt_client_keys()
        solution_by_client = self._collect_client_solution_map(version)
        client_solutions = [solution_by_client[cid] for cid in self.sorted_ids]

        if len(client_solutions) < self.min_clients:
            raise RuntimeError(
                f'Aggregation V{version} has only {len(client_solutions)} valid clients; '
                f'at least {self.min_clients} are required'
            )

        if self.personalized_offspring:
            probe_ranks, probe_size, probe_seed = self._collect_probe_ranks(version)
            results = {}
            self.current_offspring = None
            self.current_offspring_by_client = {}

            for target_cid in self.sorted_ids:
                source_ids, similarities = self._select_similar_sources(
                    target_cid=target_cid,
                    probe_ranks=probe_ranks,
                )
                parents = [solution_by_client[target_cid]] + [
                    solution_by_client[source_cid] for source_cid in source_ids
                ]
                if self.enable_offspring:
                    offspring = (
                        self._generate_evolutionary_offspring(parents)
                        if source_ids else []
                    )
                else:
                    offspring = None
                self.current_offspring_by_client[target_cid] = offspring

                results[target_cid] = {
                    'status': 'ready',
                    'offspring': offspring,
                    'round': version,
                    'diagnostics': {
                        'personalized_offspring': True,
                        'parent_count': len(parents),
                        'parent_unique': self._unique_count(parents),
                        'offspring_unique': self._unique_count(offspring),
                        'selected_source_ids': source_ids,
                        'selected_source_similarities': similarities,
                        'similarity_max': max(similarities) if similarities else None,
                        'similarity_mean': float(np.mean(similarities)) if similarities else None,
                        'probe_size': probe_size,
                        'probe_seed': probe_seed,
                    },
                }

            for target_cid, result in results.items():
                self.clients_data.update_res(cid=target_cid, version=version, data=result)
        else:
            self.current_offspring_by_client = {}
            if self.enable_offspring:
                self.current_offspring = self._generate_evolutionary_offspring(client_solutions)
            else:
                self.current_offspring = None

            result = {
                'status': 'ready',
                'offspring': self.current_offspring,
                'round': version,
                'diagnostics': {
                    'personalized_offspring': False,
                    'parent_count': len(client_solutions),
                    'parent_unique': self._unique_count(client_solutions),
                    'offspring_unique': self._unique_count(self.current_offspring),
                    'selected_source_ids': [],
                    'selected_source_similarities': [],
                    'similarity_max': None,
                    'similarity_mean': None,
                },
            }
            self.clients_data.update_res(cid=0, version=version, data=result)

        self._completed_versions.add(version)
        self.round_count = version + 1
        self._log_aggregation_stats(client_solutions, version)

    def _decrypt_client_keys(self):
        for cid, encrypted_key in self.client_keys.items():
            self.decrypted_keys[cid] = encrypted_key

    def _collect_client_solution_map(self, version: int) -> dict[int, np.ndarray]:
        solutions = {}
        for cid in self.sorted_ids:
            pkg: FedsurPackage = self.clients_data.get_src(cid=cid, version=version)
            if pkg is None:
                raise RuntimeError(f'Client {cid} update V{version} is missing')
            if cid not in self.decrypted_keys:
                raise RuntimeError(f'Client {cid} encryption key is missing')

            encrypted_data = np.asarray(pkg.data['encrypted_data'])
            decrypted_data = encrypted_data - self.decrypted_keys[cid]
            solutions[cid] = np.clip(decrypted_data, 0, 1)
        return solutions

    def _collect_client_solutions(self, version: int) -> List[np.ndarray]:
        """Compatibility helper returning solutions in stable client-id order."""
        solutions = self._collect_client_solution_map(version)
        return [solutions[cid] for cid in self.sorted_ids]

    def _collect_probe_ranks(
            self,
            version: int,
    ) -> tuple[dict[int, np.ndarray], int, int]:
        probe_ranks = {}
        expected_size = None
        expected_seed = None

        for cid in self.sorted_ids:
            pkg: FedsurPackage = self.clients_data.get_src(cid=cid, version=version)
            data = pkg.data if pkg is not None and isinstance(pkg.data, dict) else {}
            missing_fields = {'probe_rank', 'probe_size', 'probe_seed'}.difference(data)
            if missing_fields:
                raise ValueError(
                    f'Personalized aggregation is missing {sorted(missing_fields)} '
                    f'from client {cid} at version {version}'
                )

            raw_rank = np.asarray(data['probe_rank'], dtype=float).reshape(-1)
            declared_size = int(data['probe_size'])
            declared_seed = int(data['probe_seed'])
            if declared_size < 2 or raw_rank.size != declared_size:
                raise ValueError(
                    f'Client {cid} supplied an invalid probe rank size: '
                    f'declared={declared_size}, actual={raw_rank.size}'
                )
            if declared_seed < 0:
                raise ValueError(f'Client {cid} supplied a negative probe seed')
            if not np.all(np.isfinite(raw_rank)):
                raise ValueError(f'Client {cid} probe rank contains non-finite values')

            integer_rank = np.rint(raw_rank).astype(int)
            if (
                    not np.allclose(raw_rank, integer_rank, rtol=0.0, atol=0.0)
                    or not np.array_equal(np.sort(integer_rank), np.arange(declared_size))
            ):
                raise ValueError(
                    f'Client {cid} probe rank must be a permutation of '
                    f'[0, {declared_size - 1}]'
                )

            if expected_size is None:
                expected_size = declared_size
                expected_seed = declared_seed
            elif declared_size != expected_size or declared_seed != expected_seed:
                raise ValueError(
                    f'Probe protocol mismatch at client {cid}: expected '
                    f'size={expected_size}, seed={expected_seed}; got '
                    f'size={declared_size}, seed={declared_seed}'
                )
            probe_ranks[cid] = integer_rank.astype(float)

        if expected_size is None or expected_seed is None:
            raise RuntimeError(f'No probe ranks were available for aggregation V{version}')
        return probe_ranks, expected_size, expected_seed

    def _select_similar_sources(
            self,
            target_cid: int,
            probe_ranks: dict[int, np.ndarray],
    ) -> tuple[list[int], list[float]]:
        target_rank = probe_ranks[target_cid]
        candidates = []
        for source_cid in self.sorted_ids:
            if source_cid == target_cid:
                continue
            correlation = float(np.corrcoef(target_rank, probe_ranks[source_cid])[0, 1])
            if not np.isfinite(correlation):
                raise ValueError(
                    f'Non-finite rank correlation between clients '
                    f'{target_cid} and {source_cid}'
                )
            if correlation >= self.similarity_min_correlation:
                candidates.append((source_cid, correlation))

        candidates.sort(key=lambda item: (-item[1], item[0]))
        selected = candidates[:self.similarity_topk]
        return (
            [int(cid) for cid, _ in selected],
            [float(correlation) for _, correlation in selected],
        )

    @staticmethod
    def _unique_count(points) -> int:
        if points is None or len(points) == 0:
            return 0
        matrix = np.asarray(points)
        return int(np.unique(np.round(matrix, decimals=12), axis=0).shape[0])

    def _generate_evolutionary_offspring(
            self,
            parent_solutions: List[np.ndarray],
    ) -> List[np.ndarray]:
        if len(parent_solutions) < 2:
            return parent_solutions

        offspring = []
        n_parents = len(parent_solutions)
        for i in range(n_parents):
            for j in range(i + 1, n_parents):
                child1, child2 = self._crossover(parent_solutions[i], parent_solutions[j])
                offspring.extend([self._mutate(child1), self._mutate(child2)])

        if len(offspring) > self.max_offspring:
            indices = self._rng.choice(len(offspring), self.max_offspring, replace=False)
            offspring = [offspring[index] for index in indices]

        logger.info(f'Generated {len(offspring)} offspring from {n_parents} parents')
        return offspring

    def _crossover(
            self,
            parent1: np.ndarray,
            parent2: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray]:
        if self.dim is None:
            raise RuntimeError('Server dimension is not initialized')

        if self.dim <= 1:
            alpha = float(self._rng.rand())
            child1 = alpha * parent1 + (1.0 - alpha) * parent2
            child2 = (1.0 - alpha) * parent1 + alpha * parent2
            return child1, child2
        if self.dim == 2:
            crossover_point = 1
        else:
            crossover_point = int(self._rng.randint(1, self.dim))

        child1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
        child2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])
        return child1, child2

    def _mutate(self, individual: np.ndarray) -> np.ndarray:
        mutated = individual.copy()
        if self._rng.rand() < self.mutation_rate:
            if self.dim is None:
                raise RuntimeError('Server dimension is not initialized')
            mutation_point = int(self._rng.randint(self.dim))
            mutated[mutation_point] = self._rng.rand()
        return mutated

    def _fitness_values(self, version: int) -> list[float]:
        values = []
        for cid in self.sorted_ids:
            pkg: FedsurPackage = self.clients_data.get_src(cid=cid, version=version)
            if pkg is not None:
                values.append(float(pkg.data.get('fitness', np.inf)))
        return values

    def _offspring_counts(self) -> list[int]:
        if self.personalized_offspring:
            return [
                len(self.current_offspring_by_client.get(cid) or [])
                for cid in self.sorted_ids
            ]
        return [len(self.current_offspring)] if self.current_offspring is not None else [0]

    def _log_aggregation_stats(self, solutions: List[np.ndarray], version: int):
        fitness_values = self._fitness_values(version)
        offspring_counts = self._offspring_counts()
        if self.personalized_offspring:
            offspring_summary = (
                f'PersonalizedOffspringTotal={sum(offspring_counts)}, '
                f'OffspringPerClientMean={np.mean(offspring_counts):.2f}'
            )
        else:
            offspring_summary = f'Offspring={offspring_counts[0]}'
        logger.info(
            f'Aggregation V{version} completed: '
            f'Solutions={len(solutions)}, {offspring_summary}, '
            f'Best fitness={min(fitness_values):.6f}, '
            f'Avg fitness={np.mean(fitness_values):.6f}'
        )

    @property
    def num_connected_clients(self):
        return self.num_clients

    @property
    def num_active_solutions(self):
        return self.clients_data.num_clients

    def get_aggregation_stats(self):
        version = self.clients_data.available_src_ver
        fitness_values = self._fitness_values(version) if version >= 0 else []
        offspring_counts = self._offspring_counts()
        return {
            'round': self.round_count,
            'connected_clients': self.num_connected_clients,
            'active_solutions': self.num_active_solutions,
            'offspring_count': sum(offspring_counts),
            'offspring_per_client_mean': float(np.mean(offspring_counts)),
            'offspring_per_client_max': max(offspring_counts),
            'best_fitness': min(fitness_values) if fitness_values else float('inf'),
            'avg_fitness': np.mean(fitness_values) if fitness_values else float('inf'),
            'mutation_rate': self.mutation_rate,
            'dimension': self.dim,
            'personalized_offspring': self.personalized_offspring,
            'random_seed': self.random_seed,
        }


class FdsurServer(FedsurServer):
    """Standalone FDSUR server with the original default parameters."""
    __doc__ = FedsurServer.__doc__

    def __init__(self, **kwargs):
        super().__init__(**{**default_parameters(FedsurServer), **kwargs})
