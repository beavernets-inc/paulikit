# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat <mkhellat@beavernets.com>

"""The parallel drain must bound finished chunks the caller has not taken,
must stop promptly when the caller stops early or an error is raised,
and must pass a worker's error to the caller.

Chunk computations are counted by wrapping ``_parallel_worker_chunk``.
That is visible to thread workers only, so the counting tests are
thread-only; process workers are covered by the behavioural one.
"""

import concurrent.futures
import subprocess
import sys
import threading
import time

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


def _settle(computed):
    """Wait until workers stop producing, then return the count."""
    last = -1
    while last != len(computed):
        last = len(computed)
        time.sleep(0.2)
    return last


@pytest.mark.parametrize("n_workers", [2, 4, 5])
def test_paused_caller_bounds_the_backlog(computed, n_workers):
    gen = parallel_decompose_arrays(
        _matrix(True), chunk_size=CHUNK, n_workers=n_workers,
        executor="thread", assume_dense=True,
    )
    next(gen)
    ahead = _settle(computed) - 1
    rest = _within(20, lambda: sum(1 for _ in gen))
    assert rest == N_CHUNKS - 1
    # 16 * n_workers waiting, plus one chunk in each worker that had
    # already passed the check.
    assert ahead <= 17 * n_workers


def test_large_chunks_lower_the_limit(computed, monkeypatch):
    monkeypatch.setattr(fwht_module, "_MAX_WAITING_BYTES", 1)
    gen = parallel_decompose_arrays(
        _matrix(True), chunk_size=CHUNK, n_workers=4,
        executor="thread", assume_dense=True,
    )
    next(gen)
    ahead = _settle(computed) - 1
    _within(20, gen.close)
    # 2 * n_workers waiting, plus one chunk in each worker.
    assert ahead <= 3 * 4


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


def test_failed_submission_stops_the_running_workers(monkeypatch):
    # For example the system refuses another thread, or Ctrl-C arrives.
    # The workers already running fill the queue and wait for room.
    real = concurrent.futures.ThreadPoolExecutor.submit
    slices = []

    def failing(pool, func, *args, **kwargs):
        if func.__name__ == "_run_slice":
            slices.append(func)
            if len(slices) == 3:
                raise RuntimeError("can't start new thread")
        return real(pool, func, *args, **kwargs)

    monkeypatch.setattr(
        concurrent.futures.ThreadPoolExecutor, "submit", failing
    )
    with pytest.raises(RuntimeError, match="start new thread"):
        _within(20, lambda: list(parallel_decompose_arrays(
            _matrix(hermitian=True), chunk_size=CHUNK, n_workers=4,
            executor="thread",
        )))


_EXIT_SCRIPT = """
import sys, threading, time
import numpy as np
from paulikit.algorithms.fwht import parallel_decompose_arrays

rng = np.random.default_rng(7)
a = rng.standard_normal((512, 512))
gen = parallel_decompose_arrays(
    a + a.T, chunk_size=2, n_workers=4, executor="thread"
)
"""

_EXIT_CASES = {
    # The generator is still referenced when the interpreter exits.
    "end": ("next(gen); time.sleep(0.5)", 0, ""),
    "break": ("for chunk in gen: break\ntime.sleep(0.5)", 0, ""),
    "sys.exit": ("next(gen); time.sleep(0.5); sys.exit(3)", 3, ""),
    "exception": ("next(gen); time.sleep(0.5); 1 / 0", 1, ""),
    # Any other thread must get every chunk, however slowly it reads.
    "reader thread": (
        """
started = threading.Event()

def read():
    n = 0
    for chunk in gen:
        n += 1
        if n == 1:
            started.set()
            time.sleep(1.5)
    print("chunks", n, flush=True)

threading.Thread(target=read).start()
started.wait()
""",
        0,
        "chunks 256",
    ),
    # The main thread read last; the next reader has not begun yet.
    "hand-over": (
        """
def read():
    time.sleep(1.5)
    print("chunks", 1 + sum(1 for chunk in gen), flush=True)

next(gen)
threading.Thread(target=read).start()
""",
        0,
        "chunks 256",
    ),
    # Continued after the workers have stopped: an error, not a result
    # that silently ends early.
    "too late": (
        """
import atexit

def read():
    try:
        for chunk in gen:
            pass
        print("ended normally", flush=True)
    except RuntimeError as exc:
        print(exc, flush=True)

atexit.register(read)
next(gen)
""",
        0,
        "the result is incomplete",
    ),
    # Two of them must not take each other's workers for readers.
    "two generators": (
        """
other = parallel_decompose_arrays(
    a + a.T, chunk_size=2, n_workers=4, executor="thread"
)
next(gen); next(other); time.sleep(0.5)
""",
        0,
        "",
    ),
}


@pytest.mark.parametrize("case", _EXIT_CASES)
def test_interpreter_exits_with_an_unfinished_generator(case):
    body, status, output = _EXIT_CASES[case]
    done = subprocess.run(
        [sys.executable, "-c", _EXIT_SCRIPT + body],
        capture_output=True, text=True, timeout=60,
    )
    assert done.returncode == status, done.stderr
    assert output in done.stdout
