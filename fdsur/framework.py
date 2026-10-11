"""Minimal in-process interfaces for the unchanged FDSUR decision loop."""
from __future__ import annotations

import ast
from collections import defaultdict
from dataclasses import dataclass
import functools
import logging
import time
from typing import Any

logger = logging.getLogger("fdsur")
logger.addHandler(logging.NullHandler())


def default_parameters(component):
    """Read the primitive key/value defaults retained in the original class."""
    values = {}
    for line in (component.__doc__ or "").splitlines():
        line = line.strip()
        if not line:
            continue
        key, value = line.split(":", 1)
        value = value.strip()
        if value.lower() in {"true", "false"}:
            parsed = value.lower() == "true"
        else:
            try:
                parsed = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                parsed = value
        values[key.strip()] = parsed
    return values


@dataclass
class ClientPackage:
    cid: int
    action: Any


def record_runtime(name=None):
    def decorate(function):
        @functools.wraps(function)
        def wrapped(self, *args, **kwargs):
            started = time.time()
            result = function(self, *args, **kwargs)
            self.record_round_info(name or function.__name__,
                                   f"[{time.time() - started:.2f}s]")
            return result
        return wrapped
    return decorate


class Client:
    def __init__(self, problem):
        self.problem = problem
        self._server = None
        self.rounds_info = defaultdict(list)

    def bind_server(self, server):
        self._server = server
        server.register_client(self.id)

    def request_server(self, package, repeat=10, interval=1.0, msg=None):
        if self._server is None:
            raise RuntimeError("Call bind_server(server) before optimizing.")
        for _ in range(int(repeat)):
            response = self._server.handle_request(package)
            if response is not None and self.check_pkg(response):
                return response
            time.sleep(interval)
        return None

    def check_pkg(self, package):
        return True

    def record_round_info(self, name, value):
        self.rounds_info[name].append(value)

    id = property(lambda self: self.problem.id)
    name = property(lambda self: f"Client {self.id:<2}")
    dim = property(lambda self: self.problem.dim)
    obj = property(lambda self: self.problem.obj)
    fe_init = property(lambda self: self.problem.fe_init)
    fe_max = property(lambda self: self.problem.fe_max)
    lb = property(lambda self: self.problem.lb)
    ub = property(lambda self: self.problem.ub)
    solutions = property(lambda self: self.problem.solutions)
    y_min = property(lambda self: self.solutions.y_min)
    y_max = property(lambda self: self.solutions.y_max)


class Server:
    def __init__(self):
        self._active_clients = set()

    def register_client(self, client_id):
        self._add_client(client_id)

    def _add_client(self, client_id):
        self._active_clients.add(client_id)

    def _del_client(self, client_id):
        self._active_clients.remove(client_id)

    sorted_ids = property(lambda self: sorted(self._active_clients))
    num_clients = property(lambda self: len(self._active_clients))


class SyncDataManager:
    """Versioned buffers with the original latest-source-version semantics."""
    def __init__(self):
        self._source = defaultdict(dict)
        self._result = defaultdict(dict)

    def update_src(self, cid, version, data):
        self._source[cid][version] = data

    def update_res(self, cid, version, data):
        self._result[cid][version] = data

    def get_src(self, cid, version):
        return self._source.get(cid, {}).get(version)

    def get_res(self, cid, version):
        return self._result.get(cid, {}).get(version)

    @property
    def available_src_ver(self):
        if not self._source:
            return -1
        return min(max(data) for data in self._source.values())

    @property
    def num_clients(self):
        return len(self._source)
