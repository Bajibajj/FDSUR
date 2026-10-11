import json
import os
import time
from pathlib import Path

import numpy as np
from pydacefit.corr import corr_gauss
from pydacefit.dace import DACE
from pydacefit.regr import regr_constant
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, ConstantKernel
from scipy.optimize import minimize
from scipy.special import ndtr
from scipy.stats import qmc
from sklearn.base import clone
from typing import Tuple
from .framework import Client, record_runtime, default_parameters, logger

from .utils import Actions, FedsurPackage


class FedsurClient(Client):
    """
    exploration_ratio: 0.7
    mutation_rate: 0.6
    ga_generations: 20
    lcb_kappa: 2.0
    acquisition_function: lcb
    ga_parent_topk: 16
    ga_offspring_limit: 64
    use_server_offspring: true
    lcb_schedule: progress
    surrogate_variant: both
    fusion_strategy: min
    search_policy: staged
    uncertainty_scale: legacy
    calibration_window: 10
    calibration_min_observations: 3
    calibration_temperature: 2.0
    calibration_learning_rate: 0.3
    calibration_initial_gp_weight: 0.7
    calibration_min_weight: 0.1
    disagreement_penalty: 0.1
    dace_reopt_interval: 1
    rbf_reopt_interval: 1
    rbf_optimizer_restarts: 2
    train_inactive_surrogate: true
    batch_acquisition: false
    candidate_search: ga
    pool_size: 512
    pool_global_fraction_start: 0.75
    pool_global_fraction_end: 0.25
    pool_local_radius_start: 0.2
    pool_local_radius_end: 0.05
    pool_parent_topk: 4
    pool_min_history_distance: 1.0e-6
    progress_budget: 0
    send_probe_rank: false
    probe_size: 32
    probe_seed: 2026
    random_seed: -1
    connection_retries: 60
    sync_retries: 6000
    sync_interval: 0.1
    diagnostics: false
    diagnostics_dir: out/fedsur_diagnostics_raw
    diagnostic_tag: FEDSUR
    """
    def __init__(self, problem, **kwargs):
        super().__init__(problem=problem)
        
        # Algorithm parameters
        self.exploration_ratio = kwargs['exploration_ratio']
        self.mutation_rate = kwargs['mutation_rate']
        self.ga_generations = kwargs['ga_generations']
        self.lcb_kappa = kwargs['lcb_kappa']
        self.acquisition_function = str(kwargs.get('acquisition_function', 'lcb')).lower()
        # GA efficiency controls
        self.ga_parent_topk = kwargs['ga_parent_topk']
        self.ga_offspring_limit = kwargs['ga_offspring_limit']
        self.use_server_offspring = bool(kwargs['use_server_offspring'])
        self.lcb_schedule = str(kwargs['lcb_schedule']).lower()
        self.surrogate_variant = str(kwargs['surrogate_variant']).lower()
        self.fusion_strategy = str(kwargs['fusion_strategy']).lower()
        self.search_policy = str(kwargs['search_policy']).lower()
        self.uncertainty_scale = str(kwargs.get('uncertainty_scale', 'legacy')).lower()
        self.calibration_window = int(kwargs['calibration_window'])
        self.calibration_min_observations = int(kwargs['calibration_min_observations'])
        self.calibration_temperature = float(kwargs['calibration_temperature'])
        self.calibration_learning_rate = float(kwargs['calibration_learning_rate'])
        self.calibration_initial_gp_weight = float(kwargs['calibration_initial_gp_weight'])
        self.calibration_min_weight = float(kwargs['calibration_min_weight'])
        self.disagreement_penalty = float(kwargs['disagreement_penalty'])
        self.dace_reopt_interval = int(kwargs['dace_reopt_interval'])
        self.rbf_reopt_interval = int(kwargs['rbf_reopt_interval'])
        self.rbf_optimizer_restarts = int(kwargs['rbf_optimizer_restarts'])
        self.train_inactive_surrogate = bool(kwargs['train_inactive_surrogate'])
        self.batch_acquisition = bool(kwargs['batch_acquisition'])
        self.candidate_search = str(kwargs['candidate_search']).lower()
        self.pool_size = int(kwargs['pool_size'])
        self.pool_global_fraction_start = float(kwargs['pool_global_fraction_start'])
        self.pool_global_fraction_end = float(kwargs['pool_global_fraction_end'])
        self.pool_local_radius_start = float(kwargs['pool_local_radius_start'])
        self.pool_local_radius_end = float(kwargs['pool_local_radius_end'])
        self.pool_parent_topk = int(kwargs['pool_parent_topk'])
        self.pool_min_history_distance = float(kwargs['pool_min_history_distance'])
        self.progress_budget = int(kwargs['progress_budget'])
        self.send_probe_rank = bool(kwargs['send_probe_rank'])
        self.probe_size = int(kwargs['probe_size'])
        self.probe_seed = int(kwargs['probe_seed'])
        self.random_seed = int(kwargs['random_seed'])
        self.conn_retry = int(kwargs['connection_retries'])
        self.sync_retries = int(kwargs['sync_retries'])
        self.sync_interval = float(kwargs['sync_interval'])
        self.diagnostics = bool(kwargs['diagnostics'])
        self.diagnostics_dir = Path(str(kwargs['diagnostics_dir']))
        self.diagnostic_tag = str(kwargs['diagnostic_tag'])

        if self.acquisition_function not in {'lcb', 'ei'}:
            raise ValueError("acquisition_function must be 'lcb' or 'ei'")
        if self.acquisition_function == 'ei' and (
                self.surrogate_variant != 'dace' or self.search_policy != 'ga_only'
        ):
            raise ValueError("EI requires surrogate_variant='dace' and search_policy='ga_only'")
        if self.lcb_schedule not in {'fixed', 'progress'}:
            raise ValueError("lcb_schedule must be 'fixed' or 'progress'")
        if self.surrogate_variant not in {'both', 'dace', 'rbf'}:
            raise ValueError("surrogate_variant must be 'both', 'dace', or 'rbf'")
        if self.fusion_strategy not in {'min', 'calibrated'}:
            raise ValueError("fusion_strategy must be 'min' or 'calibrated'")
        if self.search_policy not in {'staged', 'ga_only'}:
            raise ValueError("search_policy must be 'staged' or 'ga_only'")
        if self.uncertainty_scale not in {'legacy', 'original'}:
            raise ValueError("uncertainty_scale must be 'legacy' or 'original'")
        if self.candidate_search not in {'ga', 'hybrid_pool'}:
            raise ValueError("candidate_search must be 'ga' or 'hybrid_pool'")
        if self.pool_size < 2:
            raise ValueError('pool_size must be at least 2')
        if not 0.0 <= self.pool_global_fraction_start <= 1.0:
            raise ValueError('pool_global_fraction_start must be within [0, 1]')
        if not 0.0 <= self.pool_global_fraction_end <= 1.0:
            raise ValueError('pool_global_fraction_end must be within [0, 1]')
        if self.pool_local_radius_start <= 0.0 or self.pool_local_radius_end <= 0.0:
            raise ValueError('pool local radii must be positive')
        if self.pool_parent_topk < 1:
            raise ValueError('pool_parent_topk must be at least 1')
        if self.pool_min_history_distance < 0.0:
            raise ValueError('pool_min_history_distance must be non-negative')
        if self.progress_budget < 0:
            raise ValueError('progress_budget must be non-negative')
        if self.calibration_window < 1:
            raise ValueError('calibration_window must be at least 1')
        if not 1 <= self.calibration_min_observations <= self.calibration_window:
            raise ValueError('calibration_min_observations must be within the calibration window')
        if self.calibration_temperature < 0.0:
            raise ValueError('calibration_temperature must be non-negative')
        if not 0.0 < self.calibration_learning_rate <= 1.0:
            raise ValueError('calibration_learning_rate must be in (0, 1]')
        if self.disagreement_penalty < 0.0:
            raise ValueError('disagreement_penalty must be non-negative')
        if not 0.0 <= self.calibration_min_weight < 0.5:
            raise ValueError('calibration_min_weight must be in [0, 0.5)')
        if not self.calibration_min_weight <= self.calibration_initial_gp_weight <= 1.0 - self.calibration_min_weight:
            raise ValueError('calibration_initial_gp_weight is outside the allowed weight range')
        if self.dace_reopt_interval < 1 or self.rbf_reopt_interval < 1:
            raise ValueError('surrogate reoptimization intervals must be at least 1')
        if self.rbf_optimizer_restarts < 0:
            raise ValueError('rbf_optimizer_restarts must be non-negative')
        if self.probe_size < 2:
            raise ValueError('probe_size must be at least 2')
        if self.probe_seed < 0:
            raise ValueError('probe_seed must be non-negative')
        if self.random_seed < -1:
            raise ValueError('random_seed must be -1 or non-negative')
        if self.conn_retry < 1:
            raise ValueError('connection_retries must be at least 1')

        if self.random_seed < 0:
            self._rng = np.random
            self._derived_random_seed = None
            self._pool_rng = np.random.RandomState()
            self._derived_pool_seed = None
        else:
            seed_sequence = np.random.SeedSequence([self.random_seed, int(self.id)])
            self._derived_random_seed = int(seed_sequence.generate_state(1)[0])
            self._rng = np.random.RandomState(self._derived_random_seed)
            pool_seed_sequence = np.random.SeedSequence([
                self.random_seed,
                int(self.id),
                0x504F4F4C,
            ])
            self._derived_pool_seed = int(pool_seed_sequence.generate_state(1)[0])
            self._pool_rng = np.random.RandomState(self._derived_pool_seed)
        
        # Model parameters
        self.gp_model = None  # Main GP+LCB model (DACE)
        self.rbf_model = None  # Auxiliary GP with RBF kernel for local search
        self._y_mean = 0.0
        self._y_std = 1.0
        self._gp_fit_ok = False
        self._rbf_fit_ok = False
        self._model_fit_count = 0
        self._gp_fit_seconds = 0.0
        self._rbf_fit_seconds = 0.0
        self._gp_reoptimized = False
        self._rbf_reoptimized = False
        self._gp_fit_skipped = False
        self._rbf_fit_skipped = False
        self._gp_error_history: list[float] = []
        self._rbf_error_history: list[float] = []
        self._gp_weight = self.calibration_initial_gp_weight
        self._rbf_weight = 1.0 - self._gp_weight
        
        # Encryption and communication
        self.key = None
        self.server_public_key = None
        self.is_first_round = True
        self.version = 0
        
        # Server offspring
        self.server_offspring_x = None
        self._server_pool_size = 0
        self._server_pool_unique = 0
        self._server_pool_min_history_distance = np.nan
        self._server_parent_count = 0
        self._server_parent_unique = 0
        self._server_personalized = False
        self._server_selected_source_ids: list[int] = []
        self._server_selected_source_similarities: list[float] = []
        self._server_similarity_max = np.nan
        self._server_similarity_mean = np.nan

        # Candidate and upload diagnostics. These fields do not affect selection.
        self._phase_strategy = 'INIT'
        self._search_operator = 'INIT'
        self._candidate_source = 'local'
        self._candidate_local_score = np.nan
        self._candidate_server_score = np.nan
        self._candidate_local_origin = 'ga'
        self._ga_candidate_score = np.nan
        self._pool_candidate_score = np.nan
        self._pool_candidate_count = 0
        self._pool_global_count = 0
        self._pool_local_count = 0
        self._pool_filtered_count = 0
        self._pool_best_min_history_distance = np.nan
        self._pool_global_fraction = np.nan
        self._pool_local_radius = np.nan
        self._selection_uncertainty = None
        self._last_uploaded_x = None
        self._upload_changed = True
        self._diagnostic_instance = time.time_ns()
        self._diagnostic_path = (
            self.diagnostics_dir
            / self.diagnostic_tag
            / f'process_{os.getpid()}'
            / f'client_{self.id:02d}.jsonl'
        )
        
        # Initialize models and key
        self._initialize_models()
        self._initialize_key()

        # Shared normalized probes use a private generator so enabling the
        # similarity protocol does not consume the algorithm's global RNG.
        self._probe_x = np.random.default_rng(self.probe_seed).random(
            (self.probe_size, self.dim)
        )
        
        # Set bounds to GLOBAL problem bounds (ignore partitions for offspring/candidates)
        self._lb = np.asarray(self.problem.lb).reshape(-1)
        self._ub = np.asarray(self.problem.ub).reshape(-1)

    def _initialize_models(self):
        """Initialize dual surrogate models"""
        # Initialize GP model (main model)
        self.gp_model = DACE(
            regr=regr_constant,
            corr=corr_gauss,
            theta=5.0 * np.ones(self.dim),
            thetaL=1e-5 * np.ones(self.dim),
            thetaU=100 * np.ones(self.dim)
        )
        
        # Initialize RBF model (auxiliary model)
        self._rbf_kernel_template = ConstantKernel(1.0, (1e-3, 1e3)) * RBF(
            length_scale=np.ones(self.dim),
            length_scale_bounds=(1e-3, 1e3),
        )
        self.rbf_model = GaussianProcessRegressor(
            kernel=clone(self._rbf_kernel_template),
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=self.rbf_optimizer_restarts,
            random_state=self._derived_random_seed,
        )

    def _initialize_key(self):
        """Initialize encryption key"""
        self.key = self._rng.rand(self.dim)

    def _random_uniform_x(self, size: int) -> np.ndarray:
        """Sample global-bound points from this client's private RNG when enabled."""
        if self.random_seed < 0:
            return self.problem.random_uniform_x(size, within_partition=False)
        return self._rng.uniform(
            low=self._lb,
            high=self._ub,
            size=(int(size), self.dim),
        )

    def optimize(self):
        """Main optimization loop with synchronous aggregation"""
        if self.is_first_round:
            self._initialization_phase()
        else:
            self._synchronous_optimization_phase()

    def _initialization_phase(self):
        """First round initialization"""
        pkg = FedsurPackage(
            cid=self.id,
            action=Actions.PUSH_INIT,
            version=self.version,
            data={'dim': self.dim},
        )
        response = self.request_server(package=pkg, msg="Push init with dim")
        if not isinstance(response, dict) or response.get('status') != 'ok':
            raise RuntimeError(f"Server rejected client initialization: {response}")

        # Do NOT resample — initial LHS solutions already exist in problem.solutions
        # Fallback only if somehow empty (should not happen under normal launcher)
        if self.solutions.size == 0:
            x_init = self._random_uniform_x(self.fe_init)
            y_init = self.problem.evaluate(x_init)
            self.solutions.append(x_init, y_init)
        
        # Train surrogate models
        self._train_surrogate_models()
        
        # Find best solution and send to server
        best_x, best_y = self._find_best_solution()
        self._send_to_server(best_x, best_y)

    def _synchronous_optimization_phase(self):
        """Synchronous optimization phase with aggregation"""
        round_version = int(self.version)
        best_before = float(np.min(self.solutions.y))

        # 1. Wait for server aggregation signal and pull offspring
        self._wait_for_aggregation_and_pull()
        
        # 2. Select model based on progress
        current_iteration = self.solutions.size - self.fe_init
        total_remaining = self.fe_max - self.fe_init
        model_strategy = self._select_model_strategy(current_iteration, total_remaining)
        
        # 3. Find next solution using selected strategy
        x_next = self._find_next_solution(model_strategy)

        evaluation_snapshot = None
        if self.diagnostics or self.fusion_strategy == 'calibrated':
            evaluation_snapshot = {
                'selected_score': self._acquisition_for_variant(x_next),
                'selected_min_history_distance': self._min_normalized_history_distance(x_next),
                'acq_components': self._acq_components(np.asarray(x_next)),
                'y_scale': float(self._y_std),
                'gp_weight': float(self._gp_weight),
                'rbf_weight': float(self._rbf_weight),
                'gp_kappa': float(self._gp_kappa()),
                'rbf_kappa': float(self._rbf_kappa()),
            }
        
        # 4. Evaluate and store
        y_next = self.problem.evaluate(x_next)
        self.solutions.append(x_next.reshape(-1, self.dim), y_next.reshape(-1, self.obj))
        candidate_y = float(np.asarray(y_next).reshape(-1)[0])
        best_after = float(np.min(self.solutions.y))

        if self.fusion_strategy == 'calibrated' and evaluation_snapshot is not None:
            self._update_calibration(
                acq_components=evaluation_snapshot['acq_components'],
                candidate_y=candidate_y,
                y_scale=evaluation_snapshot['y_scale'],
            )
        
        # 5. Update models
        self._train_surrogate_models()
        
        # 6. Send the next version. The following optimize call will block
        # until every client has uploaded this same version.
        best_x, best_y = self._find_best_solution()
        self.version += 1
        self._send_to_server(best_x, best_y)

        if self.diagnostics and evaluation_snapshot is not None:
            self._record_diagnostics(
                round_version=round_version,
                model_strategy=model_strategy,
                best_before=best_before,
                best_after=best_after,
                candidate_y=candidate_y,
                selected_score=evaluation_snapshot['selected_score'],
                selected_min_history_distance=evaluation_snapshot['selected_min_history_distance'],
                acq_components=evaluation_snapshot['acq_components'],
                y_scale=evaluation_snapshot['y_scale'],
                gp_weight_used=evaluation_snapshot['gp_weight'],
                rbf_weight_used=evaluation_snapshot['rbf_weight'],
                gp_kappa_used=evaluation_snapshot['gp_kappa'],
                rbf_kappa_used=evaluation_snapshot['rbf_kappa'],
            )

    def _select_model_strategy(self, current_iteration: int, total_remaining: int) -> str:
        """Select model based on time-based strategy"""
        if self.search_policy == 'ga_only':
            return 'CALIBRATED_GA'
        denom = max(1, total_remaining)
        progress = max(0.0, min(1.0, current_iteration / denom))
        # Use user-configured exploration_ratio to govern early phase
        early = float(self.exploration_ratio)
        mid = min(0.95, max(early + 0.2, 0.7))  # transition window ~20% budget
        if progress < early:
            return "GP+LCB"
        elif progress < mid:
            return "ALTERNATE"
        else:
            return "RBF+LOCAL"

    def _train_surrogate_models(self):
        """Train both surrogate models"""
        if self.solutions.size < 2:
            return
            
        X = self.solutions.x
        y = self.solutions.y.flatten()
        # Normalize inputs to (0,1)^d for both models
        Xn = self.problem.normalize_x(X)
        # Standardize y for DACE stability
        self._y_mean = float(np.mean(y))
        self._y_std = float(np.std(y) + 1e-12)
        yn = (y - self._y_mean) / self._y_std

        # Train GP model (DACE) on normalized X, standardized y
        self._gp_fit_skipped = (
            self.surrogate_variant == 'rbf' and not self.train_inactive_surrogate
        )
        self._gp_fit_ok = self._gp_fit_skipped
        self._gp_reoptimized = False
        self._gp_fit_seconds = 0.0
        if not self._gp_fit_skipped:
            gp_start = time.perf_counter()
            try:
                if self.dace_reopt_interval == 1:
                    candidate_gp = self.gp_model
                    self._gp_reoptimized = True
                else:
                    has_model = self.gp_model is not None and self.gp_model.model is not None
                    self._gp_reoptimized = (
                        not has_model or self._model_fit_count % self.dace_reopt_interval == 0
                    )
                    theta = (
                        np.asarray(self.gp_model.model['theta']).copy()
                        if has_model else 5.0 * np.ones(self.dim)
                    )
                    candidate_gp = DACE(
                        regr=regr_constant,
                        corr=corr_gauss,
                        theta=theta,
                        thetaL=1e-5 * np.ones(self.dim) if self._gp_reoptimized else None,
                        thetaU=100 * np.ones(self.dim) if self._gp_reoptimized else None,
                    )
                candidate_gp.fit(Xn, yn)
                self.gp_model = candidate_gp
                self._gp_fit_ok = True
            except Exception as e:
                logger.warning(f"GP training failed: {e}")
            self._gp_fit_seconds = time.perf_counter() - gp_start
        
        # Train RBF model on normalized X (let sklearn handle y normalization)
        self._rbf_fit_skipped = (
            self.surrogate_variant == 'dace' and not self.train_inactive_surrogate
        )
        self._rbf_fit_ok = self._rbf_fit_skipped
        self._rbf_reoptimized = False
        self._rbf_fit_seconds = 0.0
        if not self._rbf_fit_skipped:
            rbf_start = time.perf_counter()
            try:
                if self.rbf_reopt_interval == 1:
                    candidate_rbf = self.rbf_model
                    self._rbf_reoptimized = True
                else:
                    has_kernel = hasattr(self.rbf_model, 'kernel_')
                    self._rbf_reoptimized = (
                        not has_kernel or self._model_fit_count % self.rbf_reopt_interval == 0
                    )
                    kernel = (
                        clone(self.rbf_model.kernel_)
                        if has_kernel else clone(self._rbf_kernel_template)
                    )
                    candidate_rbf = GaussianProcessRegressor(
                        kernel=kernel,
                        alpha=1e-6,
                        normalize_y=True,
                        optimizer='fmin_l_bfgs_b' if self._rbf_reoptimized else None,
                        n_restarts_optimizer=(
                            self.rbf_optimizer_restarts if self._rbf_reoptimized else 0
                        ),
                        random_state=self._derived_random_seed,
                    )
                candidate_rbf.fit(Xn, y)
                self.rbf_model = candidate_rbf
                self._rbf_fit_ok = True
            except Exception as e:
                logger.warning(f"RBF training failed: {e}")
            self._rbf_fit_seconds = time.perf_counter() - rbf_start
        self._model_fit_count += 1

    def _find_next_solution(self, strategy: str) -> np.ndarray:
        """Find next solution using specified strategy"""
        self._phase_strategy = str(strategy)
        self._search_operator = 'UNKNOWN'
        self._candidate_source = 'local'
        self._candidate_local_score = np.nan
        self._candidate_server_score = np.nan
        self._candidate_local_origin = 'ga'
        self._ga_candidate_score = np.nan
        self._pool_candidate_score = np.nan
        self._pool_candidate_count = 0
        self._pool_global_count = 0
        self._pool_local_count = 0
        self._pool_filtered_count = 0
        self._pool_best_min_history_distance = np.nan
        self._pool_global_fraction = np.nan
        self._pool_local_radius = np.nan
        self._selection_uncertainty = None

        if self.search_policy == 'ga_only':
            return self._gp_lcb_optimization()

        # Forced single-surrogate ablations
        if self.surrogate_variant == 'dace':
            return self._gp_lcb_optimization()
        if self.surrogate_variant == 'rbf':
            return self._rbf_local_optimization()

        if strategy == "GP+LCB":
            return self._gp_lcb_optimization()
        elif strategy == "RBF+LOCAL":
            return self._rbf_local_optimization()
        elif strategy == "ALTERNATE":
            # Choose based on uncertainty
            return self._uncertainty_based_selection()
        else:
            return self._gp_lcb_optimization()

    def _gp_lcb_optimization(self) -> np.ndarray:
        """GP+LCB optimization using genetic algorithm"""
        self._search_operator = 'GA'
        acquisition = self._acquisition_for_variant
        batch_acquisition = self._acquisition_batch if self.batch_acquisition else None
        x_ga, _ = self._genetic_algorithm_optimization(
            acquisition,
            batch_fitness_func=batch_acquisition,
        )
        self._ga_candidate_score = float(acquisition(x_ga))
        self._candidate_local_score = self._ga_candidate_score
        x_local = x_ga

        if self.candidate_search == 'hybrid_pool':
            self._search_operator = 'GA+POOL'
            x_pool, pool_score = self._hybrid_pool_candidate()
            self._pool_candidate_score = float(pool_score)
            if x_pool is not None and pool_score < self._ga_candidate_score:
                x_local = x_pool
                self._candidate_local_score = float(pool_score)
                self._candidate_local_origin = 'pool'
        
        # Compare with server offspring if available
        if self.use_server_offspring and self.server_offspring_x is not None and len(self.server_offspring_x) > 0:
            x_server = self._select_best_server_offspring()
            return self._select_better_solution(x_local, x_server)

        self._candidate_source = 'local'
        return x_local

    def _hybrid_pool_candidate(self) -> tuple[np.ndarray | None, float]:
        """Select one DACE candidate from global Sobol and local trust-region pools."""
        progress = self._progress()
        global_fraction = (
            self.pool_global_fraction_start
            + progress * (
                self.pool_global_fraction_end - self.pool_global_fraction_start
            )
        )
        self._pool_global_fraction = float(global_fraction)
        n_global = int(round(self.pool_size * global_fraction))
        n_global = max(0, min(self.pool_size, n_global))
        n_local = self.pool_size - n_global
        self._pool_global_count = n_global
        self._pool_local_count = n_local

        candidates = []
        if n_global > 0:
            if self._derived_pool_seed is None:
                sobol_seed = int(self._pool_rng.randint(0, np.iinfo(np.uint32).max))
            else:
                sobol_seed_sequence = np.random.SeedSequence([
                    self._derived_pool_seed,
                    int(self.version),
                    0x534F424F,
                ])
                sobol_seed = int(sobol_seed_sequence.generate_state(1)[0])
            exponent = int(np.ceil(np.log2(n_global)))
            sampler = qmc.Sobol(d=self.dim, scramble=True, seed=sobol_seed)
            candidates.append(sampler.random_base2(exponent)[:n_global])

        if n_local > 0:
            history = self.problem.normalize_x(self.solutions.x)
            parent_count = min(self.pool_parent_topk, self.solutions.size)
            parent_indices = np.argsort(self.solutions.y.flatten())[:parent_count]
            parents = history[parent_indices]
            centers = parents[np.arange(n_local) % parent_count]
            radius = (
                self.pool_local_radius_start
                + progress * (
                    self.pool_local_radius_end - self.pool_local_radius_start
                )
            )
            self._pool_local_radius = float(radius)
            local_points = centers + self._pool_rng.normal(
                loc=0.0,
                scale=radius,
                size=(n_local, self.dim),
            )
            candidates.append(np.clip(local_points, 0.0, 1.0))

        candidates_norm = np.vstack(candidates)
        history_norm = self.problem.normalize_x(self.solutions.x)
        distances = np.linalg.norm(
            candidates_norm[:, None, :] - history_norm[None, :, :],
            axis=2,
        )
        min_distances = np.min(distances, axis=1)
        valid = min_distances > self.pool_min_history_distance
        self._pool_filtered_count = int((~valid).sum())
        candidates_norm = candidates_norm[valid]
        min_distances = min_distances[valid]
        self._pool_candidate_count = int(candidates_norm.shape[0])
        if self._pool_candidate_count == 0:
            return None, float('inf')

        candidates_x = self.problem.denormalize_x(candidates_norm)
        if self.batch_acquisition:
            scores = np.asarray(self._acquisition_batch(candidates_x), dtype=float).reshape(-1)
        else:
            scores = np.asarray([
                self._acquisition_for_variant(candidate)
                for candidate in candidates_x
            ], dtype=float)
        scores[~np.isfinite(scores)] = np.inf
        best_index = int(np.argmin(scores))
        if not np.isfinite(scores[best_index]):
            return None, float('inf')
        self._pool_best_min_history_distance = float(min_distances[best_index])
        return candidates_x[best_index], float(scores[best_index])

    def _rbf_local_optimization(self) -> np.ndarray:
        """RBF+local search optimization"""
        self._search_operator = 'RBF_LOCAL'
        if self.solutions.size == 0:
            self._candidate_source = 'local'
            return self._random_uniform_x(1)
        
        # Start from best known solution
        best_idx = np.argmin(self.solutions.y)
        x_start = self.solutions.x[best_idx]
        # Local optimization using RBF model (operate in normalized space)
        def objective(x):
            x_reshaped = x.reshape(1, -1)
            xn = self.problem.normalize_x(x_reshaped)
            pred, std = self.rbf_model.predict(xn, return_std=True)
            kappa = self._rbf_kappa()
            return float(pred - kappa * std)
        
        # Bounds for local search
        bounds = [(self._lb[i], self._ub[i]) for i in range(self.dim)]
        
        x_local = x_start
        # Multi-restart local search from top-3 incumbents
        try:
            topk = np.argsort(self.solutions.y.flatten())[:min(3, self.solutions.size)]
            for idx in topk:
                x0 = self.solutions.x[idx]
                res = minimize(objective, x0, bounds=bounds, method='L-BFGS-B')
                if res.success and float(objective(res.x)) < float(objective(x_local)):
                    x_local = res.x
        except Exception:
            pass

        self._candidate_local_score = float(self._acquisition_for_variant(x_local))
        
        # Compare with server offspring
        if self.use_server_offspring and self.server_offspring_x is not None and len(self.server_offspring_x) > 0:
            x_server = self._select_best_server_offspring()
            return self._select_better_solution(x_local, x_server)

        self._candidate_source = 'local'
        return x_local

    def _uncertainty_based_selection(self) -> np.ndarray:
        """Select model based on uncertainty"""
        if self.solutions.size == 0:
            return self._random_uniform_x(1)
        
        # Calculate uncertainty for both models
        X = self.solutions.x
        Xn = self.problem.normalize_x(X)
        
        try:
            # GP uncertainty
            _, gp_std = self.gp_model.predict(Xn, return_mse=True)
            gp_uncertainty = np.mean(np.sqrt(np.abs(gp_std)))
            
            # RBF uncertainty
            _, rbf_std = self.rbf_model.predict(Xn, return_std=True)
            rbf_uncertainty = np.mean(rbf_std)
            
            # DACE predicts standardized targets; sklearn returns original target units.
            gp_original_uncertainty = gp_uncertainty * self._y_std
            self._selection_uncertainty = {
                'scale_mode': self.uncertainty_scale,
                'gp_standardized_std': self._diagnostic_float(gp_uncertainty),
                'gp_original_std': self._diagnostic_float(gp_original_uncertainty),
                'rbf_original_std': self._diagnostic_float(rbf_uncertainty),
                'y_std': self._diagnostic_float(self._y_std),
                'legacy_operator': 'GA' if gp_uncertainty > rbf_uncertainty else 'RBF_LOCAL',
                'original_operator': 'GA' if gp_original_uncertainty > rbf_uncertainty else 'RBF_LOCAL',
            }
            if self.uncertainty_scale == 'original':
                gp_uncertainty = gp_original_uncertainty

            # Choose model with higher uncertainty (more exploration needed)
            if gp_uncertainty > rbf_uncertainty:
                return self._gp_lcb_optimization()
            else:
                return self._rbf_local_optimization()
        except:
            return self._gp_lcb_optimization()

    def _lcb_acquisition(self, x_new: np.ndarray) -> float:
        """LCB acquisition function for GP model"""
        if len(x_new.shape) == 1:
            x_new = x_new.reshape(1, -1)
        
        try:
            xn = self.problem.normalize_x(x_new)
            mean_y, var_y = self.gp_model.predict(xn, return_mse=True)
            sigma_y = np.sqrt(np.abs(var_y))
            kappa = self._gp_kappa()
            lcb = mean_y - kappa * sigma_y
            return float(np.squeeze(lcb))
        except:
            return float('inf')

    def _rbf_lcb_acquisition(self, x_new: np.ndarray) -> float:
        """LCB acquisition function for the RBF-kernel GPR model."""
        try:
            x = np.asarray(x_new).reshape(1, -1)
            xn = self.problem.normalize_x(x)
            mean_y, std_y = self.rbf_model.predict(xn, return_std=True)
            lcb = mean_y - self._rbf_kappa() * std_y
            return float(np.squeeze(lcb))
        except Exception:
            return float('inf')

    def _gp_kappa(self) -> float:
        if self.lcb_schedule == 'fixed':
            return float(self.lcb_kappa)
        return max(0.5, float(self.lcb_kappa) * (1.0 - 0.8 * self._progress()))

    def _rbf_kappa(self) -> float:
        if self.lcb_schedule == 'fixed':
            return float(self.lcb_kappa)
        return max(0.5, float(self.lcb_kappa) * (0.5 + 0.5 * self._progress()))

    def _acquisition_for_variant(self, x_new: np.ndarray) -> float:
        if self.acquisition_function == 'ei':
            return float(self._dace_expected_improvement(x_new)[0])
        if self.surrogate_variant == 'dace':
            return self._lcb_acquisition(np.asarray(x_new))
        if self.surrogate_variant == 'rbf':
            return self._rbf_lcb_acquisition(np.asarray(x_new))
        if self.fusion_strategy == 'calibrated':
            return self._calibrated_lcb(np.asarray(x_new))
        return self._blended_lcb(np.asarray(x_new))

    def _dace_expected_improvement(self, x_new: np.ndarray) -> np.ndarray:
        """Return negative EI on DACE's standardized response scale."""
        if not self._gp_fit_ok or self.solutions.size == 0:
            raise RuntimeError('EI requires a successfully fitted DACE model')
        x = np.asarray(x_new, dtype=float).reshape(-1, self.dim)
        mean, variance = self.gp_model.predict(
            self.problem.normalize_x(x), return_mse=True,
        )
        mean = np.asarray(mean, dtype=float).reshape(-1)
        variance = np.asarray(variance, dtype=float).reshape(-1)
        if mean.size != len(x) or variance.size != len(x):
            raise ValueError('DACE prediction size does not match the candidate batch')
        if not np.all(np.isfinite(mean)) or not np.all(np.isfinite(variance)):
            raise FloatingPointError('DACE returned non-finite predictions for EI')
        # Use the same MSE convention as the existing DACE-LCB branch.
        sigma = np.sqrt(np.abs(variance))
        best = (float(np.min(self.solutions.y)) - self._y_mean) / self._y_std
        if not np.isfinite(best):
            raise FloatingPointError('The standardized incumbent is not finite')
        delta = best - mean
        expected = np.maximum(delta, 0.0)
        uncertain = sigma > 0.0
        with np.errstate(over='ignore', under='ignore'):
            z = delta[uncertain] / sigma[uncertain]
            density = np.exp(-0.5 * z ** 2) / np.sqrt(2.0 * np.pi)
        expected[uncertain] = (
            delta[uncertain] * ndtr(z) + sigma[uncertain] * density
        )
        # Every existing candidate selector minimizes its acquisition score.
        return -np.maximum(expected, 0.0)

    def _acq_components_batch(
            self,
            x_new: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        x = np.asarray(x_new).reshape(-1, self.dim)
        xn = self.problem.normalize_x(x)
        size = x.shape[0]
        mu_gp = np.full(size, np.inf, dtype=float)
        std_gp = np.zeros(size, dtype=float)
        mu_rbf = np.full(size, np.inf, dtype=float)
        std_rbf = np.zeros(size, dtype=float)

        if not self._gp_fit_skipped:
            try:
                gp_mean, gp_var = self.gp_model.predict(xn, return_mse=True)
                mu_gp = np.asarray(gp_mean, dtype=float).reshape(-1) * self._y_std + self._y_mean
                std_gp = np.sqrt(np.abs(np.asarray(gp_var, dtype=float).reshape(-1))) * self._y_std
            except Exception:
                pass

        if not self._rbf_fit_skipped:
            try:
                rbf_mean, rbf_std = self.rbf_model.predict(xn, return_std=True)
                mu_rbf = np.asarray(rbf_mean, dtype=float).reshape(-1)
                std_rbf = np.asarray(rbf_std, dtype=float).reshape(-1)
            except Exception:
                pass

        mu_gp[~np.isfinite(mu_gp)] = np.inf
        std_gp[~np.isfinite(std_gp)] = 0.0
        mu_rbf[~np.isfinite(mu_rbf)] = np.inf
        std_rbf[~np.isfinite(std_rbf)] = 0.0
        return mu_gp, std_gp, mu_rbf, std_rbf

    def _calibrated_lcb(self, x_new: np.ndarray) -> float:
        return float(self._calibrated_lcb_batch(np.asarray(x_new).reshape(1, -1))[0])

    def _calibrated_lcb_batch(self, x_new: np.ndarray) -> np.ndarray:
        mu_gp, std_gp, mu_rbf, std_rbf = self._acq_components_batch(x_new)
        kappa = self._gp_kappa()
        lcb_gp = mu_gp - kappa * std_gp
        lcb_rbf = mu_rbf - kappa * std_rbf
        disagreement = np.abs(mu_gp - mu_rbf)
        scale = max(self._y_std, 1e-12)
        score = (
            self._gp_weight * lcb_gp
            + self._rbf_weight * lcb_rbf
            + self.disagreement_penalty * disagreement
        ) / scale
        score[~np.isfinite(score)] = np.inf
        return score

    def _acquisition_batch(self, x_new: np.ndarray) -> np.ndarray:
        if self.acquisition_function == 'ei':
            return self._dace_expected_improvement(x_new)
        x = np.asarray(x_new).reshape(-1, self.dim)
        if self.surrogate_variant == 'dace':
            xn = self.problem.normalize_x(x)
            try:
                mean_y, var_y = self.gp_model.predict(xn, return_mse=True)
                values = np.asarray(mean_y).reshape(-1) - self._gp_kappa() * np.sqrt(
                    np.abs(np.asarray(var_y).reshape(-1))
                )
            except Exception:
                values = np.full(x.shape[0], np.inf)
        elif self.surrogate_variant == 'rbf':
            xn = self.problem.normalize_x(x)
            try:
                mean_y, std_y = self.rbf_model.predict(xn, return_std=True)
                values = np.asarray(mean_y).reshape(-1) - self._rbf_kappa() * np.asarray(std_y).reshape(-1)
            except Exception:
                values = np.full(x.shape[0], np.inf)
        elif self.fusion_strategy == 'calibrated':
            values = self._calibrated_lcb_batch(x)
        else:
            mu_gp, std_gp, mu_rbf, std_rbf = self._acq_components_batch(x)
            kappa = self._gp_kappa()
            values = np.minimum(mu_gp - kappa * std_gp, mu_rbf - kappa * std_rbf)
        values = np.asarray(values, dtype=float).reshape(-1)
        values[~np.isfinite(values)] = np.inf
        return values

    def _update_calibration(
            self,
            acq_components: tuple[float, float, float, float],
            candidate_y: float,
            y_scale: float,
    ):
        mu_gp, _, mu_rbf, _ = acq_components
        scale = max(float(y_scale), 1e-12)
        gp_error = abs(float(mu_gp) - candidate_y) / scale
        rbf_error = abs(float(mu_rbf) - candidate_y) / scale
        if np.isfinite(gp_error):
            self._gp_error_history.append(gp_error)
        if np.isfinite(rbf_error):
            self._rbf_error_history.append(rbf_error)

        gp_recent = self._gp_error_history[-self.calibration_window:]
        rbf_recent = self._rbf_error_history[-self.calibration_window:]
        if (
                len(gp_recent) < self.calibration_min_observations
                or len(rbf_recent) < self.calibration_min_observations
        ):
            return
        errors = np.array([np.median(gp_recent), np.median(rbf_recent)], dtype=float)
        logits = -self.calibration_temperature * errors
        logits -= np.max(logits)
        qualities = np.exp(logits)
        target_gp_weight = float(qualities[0] / np.sum(qualities))
        floor = self.calibration_min_weight
        target_gp_weight = float(np.clip(target_gp_weight, floor, 1.0 - floor))
        rate = self.calibration_learning_rate
        self._gp_weight = float(np.clip(
            (1.0 - rate) * self._gp_weight + rate * target_gp_weight,
            floor,
            1.0 - floor,
        ))
        self._rbf_weight = 1.0 - self._gp_weight

    def _progress(self) -> float:
        """Overall progress fraction in [0,1]."""
        used = max(0, self.solutions.size - self.fe_init)
        configured_total = self.progress_budget or (self.fe_max - self.fe_init)
        total = max(1, configured_total)
        return max(0.0, min(1.0, used / total))

    def _acq_components(self, x_new: np.ndarray) -> tuple[float, float, float, float]:
        """Return (mu_gp_raw, sigma_gp_raw, mu_rbf_raw, sigma_rbf_raw) on original y scale.

        - GP (DACE) predictions are trained on standardized y; convert back via (y*std + mean).
        - RBF (sklearn GPR) with normalize_y handles scaling internally; treat outputs as original scale.
        """
        try:
            x = x_new if x_new.ndim == 2 else x_new.reshape(1, -1)
        except Exception:
            x = np.asarray(x_new).reshape(1, -1)

        xn = self.problem.normalize_x(x)
        # Defaults in case of failure
        mu_g_raw = np.inf
        sig_g_raw = 0.0
        mu_r_raw = np.inf
        sig_r_raw = 0.0

        # GP (DACE)
        if not self._gp_fit_skipped:
            try:
                mu_g, var_g = self.gp_model.predict(xn, return_mse=True)
                mu_g = float(np.squeeze(mu_g))
                var_g = float(np.squeeze(var_g))
                mu_g_raw = mu_g * self._y_std + self._y_mean
                sig_g_raw = float(np.sqrt(abs(var_g)) * self._y_std)
            except Exception:
                pass

        # RBF GPR (sklearn)
        if not self._rbf_fit_skipped:
            try:
                mu_r, std_r = self.rbf_model.predict(xn, return_std=True)
                mu_r_raw = float(np.squeeze(mu_r))
                sig_r_raw = float(np.squeeze(std_r))
            except Exception:
                pass

        # Sanitize NaNs/Infs
        if not np.isfinite(mu_g_raw):
            mu_g_raw = np.inf
        if not np.isfinite(sig_g_raw):
            sig_g_raw = 0.0
        if not np.isfinite(mu_r_raw):
            mu_r_raw = np.inf
        if not np.isfinite(sig_r_raw):
            sig_r_raw = 0.0

        return mu_g_raw, sig_g_raw, mu_r_raw, sig_r_raw

    def _blended_lcb(self, x_new: np.ndarray) -> float:
        """Blended LCB using both surrogates on a common scale.

        Returns the minimum of GP-LCB and RBF-LCB to conservatively pick the better suggestion.
        """
        try:
            mu_g, sg, mu_r, sr = self._acq_components(x_new)
            kappa = self._gp_kappa()
            lcb_gp = mu_g - kappa * sg
            lcb_rbf = mu_r - kappa * sr
            score = min(lcb_gp, lcb_rbf)
            if not np.isfinite(score):
                return float('inf')
            return float(score)
        except Exception:
            return float('inf')

    def _genetic_algorithm_optimization(
            self,
            fitness_func,
            batch_fitness_func=None,
    ) -> Tuple[np.ndarray, float]:
        """Genetic algorithm optimization"""
        if self.solutions.size == 0:
            x_init = self._random_uniform_x(self.fe_init)
            y_init = self.problem.evaluate(x_init)
            self.solutions.append(x_init, y_init)
        
        # Initialize population with top-k incumbents to reduce O(n^2) pairing
        population_size = min(self.fe_init, self.solutions.size)
        k = max(2, min(int(self.ga_parent_topk), population_size))
        parent_indices = np.argsort(self.solutions.y.flatten())[:k]
        population = self.solutions.x[parent_indices]
        population_size = population.shape[0]
        
        best_solution = population[0]
        best_fitness = fitness_func(best_solution)
        
        no_improve = 0
        last_best = best_fitness
        for generation in range(self.ga_generations):
            # Generate limited offspring
            offspring = self._generate_offspring(population, limit=int(self.ga_offspring_limit))
            if batch_fitness_func is None:
                off_fit = np.asarray([fitness_func(ind) for ind in offspring], dtype=float)
                pop_fit = np.asarray([fitness_func(ind) for ind in population], dtype=float)
            else:
                off_fit = np.asarray(batch_fitness_func(offspring), dtype=float).reshape(-1)
                pop_fit = np.asarray(batch_fitness_func(population), dtype=float).reshape(-1)
            # Combine and select elites
            combined_population = np.vstack([population, offspring])
            combined_fitness = np.concatenate([pop_fit, off_fit])
            best_indices = np.argsort(combined_fitness)[:population_size]
            population = combined_population[best_indices]
            # Update best solution
            current_best_idx = int(np.argmin(combined_fitness))
            current_best_fit = combined_fitness[current_best_idx]
            if current_best_fit < best_fitness:
                best_solution = combined_population[current_best_idx]
                best_fitness = current_best_fit
            # Early stop if no progress for 3 generations
            if best_fitness < last_best - 1e-12:
                no_improve = 0
                last_best = best_fitness
            else:
                no_improve += 1
                if no_improve >= 3:
                    break
        
        return best_solution, best_fitness

    def _generate_offspring(self, population: np.ndarray, limit: int | None = None) -> np.ndarray:
        """Generate offspring through crossover and mutation, optionally limited in count"""
        offspring = []
        n_parents = len(population)
        max_child = int(limit) if limit is not None and limit > 0 else n_parents * (n_parents - 1)
        for i in range(n_parents):
            for j in range(i + 1, n_parents):
                # Crossover
                child1, child2 = self._crossover(population[i], population[j])
                # Mutation
                child1 = self._mutate(child1)
                child2 = self._mutate(child2)
                offspring.extend([child1, child2])
                if len(offspring) >= max_child:
                    return np.array(offspring[:max_child])
        return np.array(offspring)

    def _crossover(self, parent1: np.ndarray, parent2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Single-point crossover with safe handling for low dimensions.

        - For dim <= 1: use arithmetic blending to create diversity.
        - For dim == 2: fixed cut at index 1.
        - Else: standard single-point crossover with a random cut in (0, dim).
        """
        d = int(self.dim)
        if d <= 1:
            alpha = float(self._rng.rand())
            child1 = alpha * parent1 + (1.0 - alpha) * parent2
            child2 = (1.0 - alpha) * parent1 + alpha * parent2
            return child1, child2
        elif d == 2:
            crossover_point = 1
        else:
            crossover_point = int(self._rng.randint(1, d - 1))

        child1 = np.concatenate([parent1[:crossover_point], parent2[crossover_point:]])
        child2 = np.concatenate([parent2[:crossover_point], parent1[crossover_point:]])
        return child1, child2

    def _mutate(self, individual: np.ndarray) -> np.ndarray:
        """Mutation with specified mutation rate"""
        if self._rng.rand() < self.mutation_rate:
            mutation_point = self._rng.randint(self.dim)
            individual[mutation_point] = self._rng.uniform(
                self._lb[mutation_point],
                self._ub[mutation_point],
            )
        return individual.copy()

    def _select_best_server_offspring(self) -> np.ndarray:
        """Select best solution from server offspring"""
        if self.server_offspring_x is None or len(self.server_offspring_x) == 0:
            return self._random_uniform_x(1)
        
        # Evaluate server offspring with the acquisition selected for this ablation.
        try:
            if self.batch_acquisition:
                scores = self._acquisition_batch(np.asarray(self.server_offspring_x))
            else:
                scores = [
                    self._acquisition_for_variant(np.asarray(x).reshape(1, -1))
                    for x in self.server_offspring_x
                ]
            best_idx = int(np.argmin(scores))
            self._candidate_server_score = float(scores[best_idx])
            return self.server_offspring_x[best_idx]
        except Exception:
            # Random selection if scoring fails
            self._candidate_server_score = float('inf')
            return self.server_offspring_x[0]

    def _select_better_solution(self, x1: np.ndarray, x2: np.ndarray) -> np.ndarray:
        """Select better solution between two candidates"""
        try:
            s1 = self._acquisition_for_variant(np.asarray(x1).reshape(1, -1))
            s2 = self._acquisition_for_variant(np.asarray(x2).reshape(1, -1))
            self._candidate_local_score = float(s1)
            self._candidate_server_score = float(s2)
            if s1 < s2:
                self._candidate_source = 'local'
                return x1
            self._candidate_source = 'server'
            return x2
        except Exception:
            self._candidate_source = 'local'
            return x1

    def _min_normalized_history_distance(self, x_new: np.ndarray) -> float:
        if self.solutions.size == 0:
            return float('inf')
        x_norm = self.problem.normalize_x(np.asarray(x_new).reshape(1, -1))
        history_norm = self.problem.normalize_x(self.solutions.x)
        return float(np.min(np.linalg.norm(history_norm - x_norm, axis=1)))

    @staticmethod
    def _diagnostic_float(value):
        try:
            result = float(np.asarray(value).reshape(-1)[0])
        except Exception:
            return None
        return result if np.isfinite(result) else None

    def _record_diagnostics(
            self,
            round_version: int,
            model_strategy: str,
            best_before: float,
            best_after: float,
            candidate_y: float,
            selected_score: float,
            selected_min_history_distance: float,
            acq_components: tuple[float, float, float, float],
            y_scale: float,
            gp_weight_used: float,
            rbf_weight_used: float,
            gp_kappa_used: float,
            rbf_kappa_used: float,
    ):
        mu_gp, std_gp, mu_rbf, std_rbf = acq_components
        gp_abs_error = abs(mu_gp - candidate_y) if np.isfinite(mu_gp) else np.nan
        rbf_abs_error = abs(mu_rbf - candidate_y) if np.isfinite(mu_rbf) else np.nan
        record = {
            'schema_version': 1,
            'timestamp_ns': time.time_ns(),
            'instance_id': self._diagnostic_instance,
            'tag': self.diagnostic_tag,
            'client_id': int(self.id),
            'round_version': int(round_version),
            'uploaded_version': int(self.version),
            'solution_size': int(self.solutions.size),
            'phase_strategy': str(model_strategy),
            'search_operator': self._search_operator,
            'surrogate_variant': self.surrogate_variant,
            'acquisition_function': self.acquisition_function,
            'fusion_strategy': self.fusion_strategy,
            'search_policy': self.search_policy,
            'selection_uncertainty': self._selection_uncertainty,
            'candidate_search': self.candidate_search,
            'progress_budget': int(self.progress_budget),
            'lcb_schedule': self.lcb_schedule,
            'random_seed': int(self.random_seed),
            'derived_random_seed': self._derived_random_seed,
            'candidate_source': self._candidate_source,
            'candidate_local_origin': self._candidate_local_origin,
            'use_server_offspring': bool(self.use_server_offspring),
            'selected_score': self._diagnostic_float(selected_score),
            'local_score': self._diagnostic_float(self._candidate_local_score),
            'server_score': self._diagnostic_float(self._candidate_server_score),
            'ga_candidate_score': self._diagnostic_float(self._ga_candidate_score),
            'pool_candidate_score': self._diagnostic_float(self._pool_candidate_score),
            'pool_candidate_count': int(self._pool_candidate_count),
            'pool_global_count': int(self._pool_global_count),
            'pool_local_count': int(self._pool_local_count),
            'pool_filtered_count': int(self._pool_filtered_count),
            'pool_global_fraction': self._diagnostic_float(self._pool_global_fraction),
            'pool_local_radius': self._diagnostic_float(self._pool_local_radius),
            'pool_best_min_history_distance': self._diagnostic_float(
                self._pool_best_min_history_distance
            ),
            'selected_min_history_distance': self._diagnostic_float(selected_min_history_distance),
            'server_pool_size': int(self._server_pool_size),
            'server_pool_unique': int(self._server_pool_unique),
            'server_pool_min_history_distance': self._diagnostic_float(
                self._server_pool_min_history_distance
            ),
            'server_parent_count': int(self._server_parent_count),
            'server_parent_unique': int(self._server_parent_unique),
            'server_personalized': bool(self._server_personalized),
            'server_selected_source_ids': self._server_selected_source_ids,
            'server_selected_source_similarities': [
                self._diagnostic_float(value)
                for value in self._server_selected_source_similarities
            ],
            'server_similarity_max': self._diagnostic_float(self._server_similarity_max),
            'server_similarity_mean': self._diagnostic_float(self._server_similarity_mean),
            'mu_gp': self._diagnostic_float(mu_gp),
            'std_gp': self._diagnostic_float(std_gp),
            'mu_rbf': self._diagnostic_float(mu_rbf),
            'std_rbf': self._diagnostic_float(std_rbf),
            'gp_abs_error': self._diagnostic_float(gp_abs_error),
            'rbf_abs_error': self._diagnostic_float(rbf_abs_error),
            'gp_scaled_abs_error': self._diagnostic_float(gp_abs_error / max(y_scale, 1e-12)),
            'rbf_scaled_abs_error': self._diagnostic_float(rbf_abs_error / max(y_scale, 1e-12)),
            'gp_kappa': self._diagnostic_float(gp_kappa_used),
            'rbf_kappa': self._diagnostic_float(rbf_kappa_used),
            'gp_weight_used': self._diagnostic_float(gp_weight_used),
            'rbf_weight_used': self._diagnostic_float(rbf_weight_used),
            'gp_weight_next': self._diagnostic_float(self._gp_weight),
            'rbf_weight_next': self._diagnostic_float(self._rbf_weight),
            'gp_fit_seconds': self._diagnostic_float(self._gp_fit_seconds),
            'rbf_fit_seconds': self._diagnostic_float(self._rbf_fit_seconds),
            'gp_reoptimized': bool(self._gp_reoptimized),
            'rbf_reoptimized': bool(self._rbf_reoptimized),
            'gp_fit_skipped': bool(self._gp_fit_skipped),
            'rbf_fit_skipped': bool(self._rbf_fit_skipped),
            'candidate_y': self._diagnostic_float(candidate_y),
            'best_before': self._diagnostic_float(best_before),
            'best_after': self._diagnostic_float(best_after),
            'candidate_gain': self._diagnostic_float(best_before - candidate_y),
            'best_gain': self._diagnostic_float(best_before - best_after),
            'relative_candidate_gain': self._diagnostic_float(
                (best_before - candidate_y) / max(abs(best_before), 1e-12)
            ),
            'relative_best_gain': self._diagnostic_float(
                (best_before - best_after) / max(abs(best_before), 1e-12)
            ),
            'upload_changed': bool(self._upload_changed),
            'gp_fit_ok': bool(self._gp_fit_ok),
            'rbf_fit_ok': bool(self._rbf_fit_ok),
        }

        self._diagnostic_path.parent.mkdir(parents=True, exist_ok=True)
        with self._diagnostic_path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, sort_keys=True) + '\n')

        self.record_round_info('CandidateSource', self._candidate_source)
        self.record_round_info('LocalCandidateOrigin', self._candidate_local_origin)
        self.record_round_info('BestGain', f"{best_before - best_after:.6e}")
        self.record_round_info('CandidateGain', f"{best_before - candidate_y:.6e}")
        self.record_round_info('SelectedMinDist', f"{selected_min_history_distance:.6e}")
        self.record_round_info('GPAbsErr', f"{gp_abs_error:.6e}")
        self.record_round_info('RBFAbsErr', f"{rbf_abs_error:.6e}")
        self.record_round_info('UploadChanged', str(bool(self._upload_changed)))
        self.record_round_info(
            'ServerSources',
            ','.join(str(cid) for cid in self._server_selected_source_ids),
        )

    def _find_best_solution(self) -> Tuple[np.ndarray, float]:
        """Find best solution from current solutions"""
        if self.solutions.size == 0:
            x_random = self._random_uniform_x(1)
            y_random = self.problem.evaluate(x_random)
            return x_random.flatten(), float(y_random)
        
        best_idx = np.argmin(self.solutions.y)
        return self.solutions.x[best_idx], float(self.solutions.y[best_idx])

    def _build_probe_rank(self) -> list[int] | None:
        """Rank shared normalized probes by the active DACE prediction."""
        if not self.send_probe_rank:
            return None
        if self._gp_fit_skipped or not self._gp_fit_ok:
            raise RuntimeError('Probe ranking requires a successfully trained DACE model')
        if self.gp_model is None or self.gp_model.model is None:
            raise RuntimeError('Probe ranking requested before the DACE model was fitted')

        try:
            predictions = np.asarray(
                self.gp_model.predict(self._probe_x, return_mse=False),
                dtype=float,
            ).reshape(-1)
        except Exception as error:
            raise RuntimeError('Failed to predict the shared similarity probes') from error
        if predictions.size != self.probe_size or not np.all(np.isfinite(predictions)):
            raise RuntimeError(
                f'Invalid probe predictions: expected {self.probe_size} finite values, '
                f'got shape {predictions.shape}'
            )

        order = np.argsort(predictions, kind='mergesort')
        ranks = np.empty(self.probe_size, dtype=int)
        ranks[order] = np.arange(self.probe_size, dtype=int)
        return ranks.tolist()

    def _send_to_server(self, best_x: np.ndarray, best_y: float):
        """Send encrypted best solution to server"""
        # Normalize then encrypt data using simple addition
        best_x = best_x.reshape(1, -1)
        best_x_norm = self.problem.normalize_x(best_x).reshape(-1)
        self._upload_changed = (
            self._last_uploaded_x is None
            or not np.allclose(best_x_norm, self._last_uploaded_x, rtol=0.0, atol=1e-12)
        )
        self._last_uploaded_x = best_x_norm.copy()
        encrypted_data = best_x_norm + self.key
        
        # Encrypt key using Paillier (simulated)
        encrypted_key = self.key if self.is_first_round else None
        
        data = {
            'encrypted_data': encrypted_data,
            'encrypted_key': encrypted_key,
            'fitness': float(best_y),
            'data_size': self.solutions.size
        }
        probe_rank = self._build_probe_rank()
        if probe_rank is not None:
            data.update({
                'probe_rank': probe_rank,
                'probe_size': self.probe_size,
                'probe_seed': self.probe_seed,
            })
        
        pkg = FedsurPackage(
            cid=self.id,
            action=Actions.PUSH_UPDATE,
            version=self.version,
            data=data,
        )
        response = self.request_server(package=pkg, msg=f"Push update V{self.version}")
        if not isinstance(response, dict) or response.get('status') != 'ok':
            raise RuntimeError(f"Server rejected update V{self.version}: {response}")
        
        self.is_first_round = False

    def _wait_for_aggregation_and_pull(self):
        """Wait for server aggregation signal and pull offspring"""
        self.record_round_info('SyncWait', f"Waiting for aggregation V{self.version}")
        self._pull_server_offspring()
        self.record_round_info('SyncComplete', f"Aggregation V{self.version} complete")

    def _send_and_wait_for_sync(self, best_x: np.ndarray, best_y: float):
        """Compatibility wrapper for sending a versioned client update."""
        self.version += 1
        self._send_to_server(best_x, best_y)

    @record_runtime(name='PullOffspring')
    def _pull_server_offspring(self):
        """Pull offspring from server"""
        self._server_pool_size = 0
        self._server_pool_unique = 0
        self._server_pool_min_history_distance = np.nan
        self._server_parent_count = 0
        self._server_parent_unique = 0
        self._server_personalized = False
        self._server_selected_source_ids = []
        self._server_selected_source_similarities = []
        self._server_similarity_max = np.nan
        self._server_similarity_mean = np.nan

        pkg = FedsurPackage(
            cid=self.id,
            action=Actions.PULL_UPDATE,
            version=self.version,
        )
        response = self.request_server(
            package=pkg,
            repeat=self.sync_retries,
            interval=self.sync_interval,
            msg=f"Pull aggregation V{self.version}",
        )
        if response is None:
            raise TimeoutError(f"Aggregation V{self.version} was not ready after {self.sync_retries} retries")
        if not isinstance(response, dict) or response.get('status') != 'ready':
            raise RuntimeError(f"Invalid aggregation response V{self.version}: {response}")
        if response.get('round') != self.version:
            raise RuntimeError(
                f"Aggregation version mismatch: expected {self.version}, got {response.get('round')}"
            )

        server_diagnostics = response.get('diagnostics', {})
        if isinstance(server_diagnostics, dict):
            self._server_parent_count = int(server_diagnostics.get('parent_count', 0))
            self._server_parent_unique = int(server_diagnostics.get('parent_unique', 0))
            self._server_personalized = bool(
                server_diagnostics.get('personalized_offspring', False)
            )
            self._server_selected_source_ids = [
                int(cid) for cid in server_diagnostics.get('selected_source_ids', [])
            ]
            self._server_selected_source_similarities = [
                float(value)
                for value in server_diagnostics.get('selected_source_similarities', [])
            ]
            similarity_max = server_diagnostics.get('similarity_max')
            similarity_mean = server_diagnostics.get('similarity_mean')
            self._server_similarity_max = (
                float(similarity_max) if similarity_max is not None else np.nan
            )
            self._server_similarity_mean = (
                float(similarity_mean) if similarity_mean is not None else np.nan
            )

        raw = response.get('offspring')
        if not self.use_server_offspring or raw is None or len(raw) == 0:
            self.server_offspring_x = None
            self.record_round_info('ServerOffspring', 'Received 0 offspring')
            return

        arr = np.asarray(raw)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        if self.diagnostics:
            self._server_pool_size = int(arr.shape[0])
            self._server_pool_unique = int(
                np.unique(np.round(arr, decimals=12), axis=0).shape[0]
            )
            history = self.problem.normalize_x(self.solutions.x)
            distances = np.linalg.norm(arr[:, None, :] - history[None, :, :], axis=2)
            self._server_pool_min_history_distance = float(np.min(distances))
        self.server_offspring_x = self.problem.denormalize_x(arr)
        self.record_round_info('ServerOffspring', f"Received {len(self.server_offspring_x)} offspring")


class FdsurClient(FedsurClient):
    __doc__ = FedsurClient.__doc__

    def __init__(self, problem, **kwargs):
        self.ablation_score = "mean"
        super().__init__(problem, **{**default_parameters(FedsurClient), **kwargs})
        if self.acquisition_function != "lcb" or self.fusion_strategy != "min":
            raise ValueError("FDSUR requires LCB and fusion_strategy=min")
        if self.surrogate_variant != "both":
            raise ValueError("FDSUR requires surrogate_variant=both")

    def _ablation_acquisition_batch(self, x_new):
        """Average the two LCBs on the original target scale."""
        x = np.asarray(x_new, dtype=float).reshape(-1, self.dim)
        mu_gp, std_gp, mu_rbf, std_rbf = self._acq_components_batch(x)
        kappa = self._gp_kappa()
        with np.errstate(invalid="ignore", over="ignore"):
            gp_lcb = np.asarray(mu_gp, dtype=float) - kappa * np.asarray(std_gp, dtype=float)
            rbf_lcb = np.asarray(mu_rbf, dtype=float) - kappa * np.asarray(std_rbf, dtype=float)

        valid_gp = np.isfinite(gp_lcb)
        valid_rbf = np.isfinite(rbf_lcb)
        score = np.full(x.shape[0], np.inf, dtype=float)
        both = valid_gp & valid_rbf
        # Halving before addition avoids overflow of two large finite values.
        score[both] = 0.5 * gp_lcb[both] + 0.5 * rbf_lcb[both]
        score[valid_gp & ~valid_rbf] = gp_lcb[valid_gp & ~valid_rbf]
        score[valid_rbf & ~valid_gp] = rbf_lcb[valid_rbf & ~valid_gp]
        score = np.asarray(score, dtype=float).reshape(-1)
        score[~np.isfinite(score)] = np.inf
        return score

    def _acquisition_for_variant(self, x_new):
        x = np.asarray(x_new, dtype=float).reshape(1, self.dim)
        return float(self._ablation_acquisition_batch(x)[0])

    def _acquisition_batch(self, x_new):
        return self._ablation_acquisition_batch(x_new)
