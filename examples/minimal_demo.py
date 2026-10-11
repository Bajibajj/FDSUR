"""A synchronous, in-process FDSUR example with three shifted Sphere tasks."""
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from fdsur import FdsurClient, FdsurServer


class SolutionArchive:
    def __init__(self, dim):
        self.x = np.empty((0, dim), dtype=float)
        self.y = np.empty((0, 1), dtype=float)
        self.num_updated = 0

    def append(self, x, y):
        x = np.asarray(x, dtype=float).reshape(-1, self.x.shape[1])
        y = np.asarray(y, dtype=float).reshape(-1, 1)
        if len(x) != len(y):
            raise ValueError("Candidate and objective counts do not match.")
        self.x = np.vstack([self.x, x])
        self.y = np.vstack([self.y, y])
        self.num_updated = len(y)

    size = property(lambda self: len(self.y))
    y_min = property(lambda self: float(np.min(self.y)))
    y_max = property(lambda self: float(np.max(self.y)))


class ShiftedSphereProblem:
    """Objective evaluations return values; the FDSUR client records them."""
    def __init__(self, cid, shift, dim=3, fe_init=12, fe_max=24, seed=0):
        self.id = cid
        self.name = f"shifted_sphere_{cid}"
        self.dim, self.obj = dim, 1
        self.fe_init, self.fe_max = fe_init, fe_max
        self.lb = -5.0 * np.ones(dim)
        self.ub = 5.0 * np.ones(dim)
        self.shift = np.asarray(shift, dtype=float).reshape(1, dim)
        self.rng = np.random.default_rng(seed)
        self.auto_update_solutions = False
        self.objective_calls = 0
        self.solutions = SolutionArchive(dim)
        x = self.random_uniform_x(fe_init)
        self.solutions.append(x, self.evaluate(x))

    @property
    def fe_available(self):
        return max(0, self.fe_max - self.objective_calls)

    def normalize_x(self, x):
        return (np.asarray(x) - self.lb) / (self.ub - self.lb)

    def denormalize_x(self, x):
        return np.asarray(x) * (self.ub - self.lb) + self.lb

    def random_uniform_x(self, size, within_partition=False):
        return self.rng.uniform(self.lb, self.ub, size=(int(size), self.dim))

    def evaluate(self, x):
        x = np.asarray(x, dtype=float).reshape(-1, self.dim)
        if len(x) > self.fe_available:
            raise ValueError("The evaluation budget would be exceeded.")
        y = np.sum((x - self.shift) ** 2, axis=1, keepdims=True)
        self.objective_calls += len(x)
        return y


def initialize_clients(clients, server):
    # Register everyone before the initial upload to preserve the round barrier.
    for client in clients:
        client.bind_server(server)
    for client in clients:
        client.optimize()
    server.aggregate()


def synchronous_round(clients, server):
    if any(client.problem.fe_available <= 0 for client in clients):
        raise ValueError("All synchronous clients must have remaining budget.")
    for client in clients:
        before = client.solutions.size
        client.optimize()
        if client.solutions.size != before + 1:
            raise RuntimeError("An optimization step must record exactly one point.")
    server.aggregate()


def main():
    shifts = [
        np.array([0.0, 0.0, 0.0]),
        np.array([0.5, 0.5, 0.5]),
        np.array([2.0, -1.0, 1.0]),
    ]
    server = FdsurServer(expected_clients=len(shifts), random_seed=83)
    clients = [
        FdsurClient(ShiftedSphereProblem(cid, shift, seed=100 + cid),
                    random_seed=71)
        for cid, shift in enumerate(shifts, start=1)
    ]
    initialize_clients(clients, server)
    for _ in range(clients[0].fe_max - clients[0].fe_init):
        synchronous_round(clients, server)
    for client in clients:
        assert client.problem.objective_calls == client.solutions.size == client.fe_max
        print(f"client={client.id} evaluations={client.solutions.size} "
              f"best={client.y_min:.6f}")


if __name__ == "__main__":
    main()
