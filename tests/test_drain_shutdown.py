# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat <mkhellat@beavernets.com>

"""The parallel drain must stop promptly when the caller stops early
or an error is raised, and must pass a worker's error to the caller.

Chunk computations are counted by wrapping ``_parallel_worker_chunk``.
That is visible to thread workers only, so the counting tests are
thread-only; process workers are covered by the behavioural one.
"""

import threading

import numpy as np
import pytest

import paulikit.algorithms.fwht as fwht_module
from paulikit.algorithms.fwht import parallel_decompose_arrays

DIM = 512
CHUNK = 2
N_CHUNKS = DIM // CHUNK


def _matrix(hermitian):
    rng = np.random.default_rng(7)
    a = rng.standard_normal((DIM, DIM)) + 1j * rng.standard_normal((DIM, DIM))
    return (a + a.conj().T) / 2 if hermitian else a


@pytest.fixture
def computed(monkeypatch):
    """List that grows by one for each chunk a worker computes."""
    calls = []
    real = fwht_module._parallel_worker_chunk

    def counting(*args):
        calls.append(args[0])
        return real(*args)

    monkeypatch.setattr(fwht_module, "_parallel_worker_chunk", counting)
    return calls


def _within(seconds, func):
    """Run func in a daemon thread; fail rather than hang the suite."""
    box = {}

    def target():
        try:
            box["value"] = func()
        except BaseException as exc:  # re-raised in the caller below
            box["error"] = exc

    t = threading.Thread(target=target, daemon=True)
    t.start()
    t.join(seconds)
    assert not t.is_alive(), f"still running after {seconds} s"
    if "error" in box:
        raise box["error"]
    return box.get("value")


def test_closing_early_stops_the_workers(computed):
    gen = parallel_decompose_arrays(
        _matrix(True), chunk_size=CHUNK, n_workers=4,
        executor="thread", assume_dense=True,
    )
    next(gen)
    _within(20, gen.close)
    assert len(computed) < N_CHUNKS // 2


def test_hermitian_error_stops_the_workers(computed):
    def run():
        for _ in parallel_decompose_arrays(
            _matrix(False), chunk_size=CHUNK, n_workers=4,
            executor="thread", assume_dense=True,
        ):
            pass

    with pytest.raises(ValueError, match="imaginary part"):
        _within(20, run)
    assert len(computed) < N_CHUNKS // 2


def test_worker_error_reaches_the_caller(monkeypatch):
    def broken(*args):
        raise RuntimeError("kernel failed")

    monkeypatch.setattr(fwht_module, "_parallel_worker_chunk", broken)
    with pytest.raises(RuntimeError, match="kernel failed"):
        _within(20, lambda: list(parallel_decompose_arrays(
            _matrix(True), chunk_size=CHUNK, n_workers=4,
            executor="thread", assume_dense=True,
        )))


@pytest.mark.parametrize("executor", ["thread", "process"])
def test_early_close_then_resume_is_complete(tmp_path, executor):
    op = _matrix(True)
    kwargs = dict(chunk_size=CHUNK, n_workers=4, executor=executor,
                  assume_dense=True, checkpoint_path=tmp_path / "c.pkcp")
    gen = parallel_decompose_arrays(op, **kwargs)
    next(gen)
    _within(20, gen.close)
    n = _within(30, lambda: sum(
        len(c) for _x, _z, c in parallel_decompose_arrays(op, **kwargs)
    ))
    full = sum(len(c) for _x, _z, c in parallel_decompose_arrays(
        op, chunk_size=CHUNK, n_workers=1, assume_dense=True))
    assert n == full
