# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Mohammadreza Khellat <mkhellat@beavernets.com>

"""A checkpoint that was interrupted and resumed must hold every term
once.

It is not enough that the resumed run yields the right terms: the file
is read again later, with ``iter_checkpoint_chunks`` or by another run.
"""

import numpy as np
import pytest

import paulikit.algorithms.fwht as fwht_module
from paulikit.algorithms.fwht import (
    fwht_pauli_terms_iter,
    iter_checkpoint_chunks,
    parallel_decompose_arrays,
    terms_from_arrays,
)

N_QUBITS = 6
DIM = 2**N_QUBITS
PATHS = ["sequential", "thread", "process"]
PROGRESS_SUFFIX = {
    "sequential": ".progress.json",
    "thread": ".parallel_progress.json",
    "process": ".parallel_progress.json",
}


def _operator():
    a = np.random.default_rng(11).standard_normal((DIM, DIM))
    return a + a.T


def _run(path, checkpoint, chunk_size=4, **kwargs):
    """List of (label, value), so that a repeated term is seen."""
    if path == "sequential":
        return [
            item
            for terms in fwht_pauli_terms_iter(
                _operator(), chunk_size=chunk_size,
                checkpoint_path=checkpoint, **kwargs,
            )
            for item in terms.items()
        ]
    return [
        item
        for x, z, c in parallel_decompose_arrays(
            _operator(), chunk_size=chunk_size, n_workers=2, executor=path,
            checkpoint_path=checkpoint, **kwargs,
        )
        for item in terms_from_arrays(x, z, c, N_QUBITS).items()
    ]


def _read(checkpoint):
    return [
        item
        for _, x, z, c in iter_checkpoint_chunks(checkpoint)
        for item in terms_from_arrays(x, z, c, N_QUBITS).items()
    ]


def _assert_complete(items):
    reference = dict(_run("sequential", None))
    assert len(items) == len(reference)
    got = dict(items)
    assert got.keys() == reference.keys()
    for label, value in reference.items():
        assert got[label] == pytest.approx(value, abs=1e-12)


def _interrupt(path, checkpoint, monkeypatch, where):
    """Stop a run at its 5th chunk: before the progress record is
    written, or in the middle of the frame."""
    real_frame = fwht_module._append_checkpoint_frame
    real_record = fwht_module._append_progress_record
    frames = []

    def frame(checkpoint_path, *args):
        real_frame(checkpoint_path, *args)
        frames.append(checkpoint_path.stat().st_size)
        if where != "unmarked" and len(frames) == 5:
            keep = {"torn payload": 40, "torn header": 7}[where]
            with open(checkpoint_path, "r+b") as f:
                f.truncate(frames[-2] + keep)
            raise KeyboardInterrupt

    def record(progress_path, chunk_index):
        if len(frames) == 5:
            raise KeyboardInterrupt
        real_record(progress_path, chunk_index)

    with monkeypatch.context() as m:
        m.setattr(fwht_module, "_append_checkpoint_frame", frame)
        m.setattr(fwht_module, "_append_progress_record", record)
        with pytest.raises(KeyboardInterrupt):
            _run(path, checkpoint)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("where", ["unmarked", "torn payload", "torn header"])
def test_file_is_right_after_interrupt_and_resume(
    tmp_path, monkeypatch, path, where
):
    checkpoint = tmp_path / "c.bin"
    _interrupt(path, checkpoint, monkeypatch, where)

    _assert_complete(_run(path, checkpoint))  # the resumed run
    _assert_complete(_read(checkpoint))       # the file it leaves
    _assert_complete(_run(path, checkpoint))  # and a run from that file


@pytest.mark.parametrize("path", PATHS)
def test_torn_progress_record_does_not_shift_later_ones(
    tmp_path, monkeypatch, path
):
    checkpoint = tmp_path / "c.bin"
    _interrupt(path, checkpoint, monkeypatch, "unmarked")
    with open(str(checkpoint) + PROGRESS_SUFFIX[path], "ab") as f:
        f.write(b"\x05\x00\x00")

    _assert_complete(_run(path, checkpoint))
    _assert_complete(_read(checkpoint))
    _assert_complete(_run(path, checkpoint))


@pytest.mark.parametrize("path", PATHS)
def test_record_without_its_frame_is_computed_again(tmp_path, path):
    # A system crash can keep the record and lose the frame.
    checkpoint = tmp_path / "c.bin"
    _run(path, checkpoint)
    with open(checkpoint, "r+b") as f:
        f.truncate(checkpoint.stat().st_size - 100)

    _assert_complete(_run(path, checkpoint))
    _assert_complete(_read(checkpoint))


@pytest.mark.parametrize("path", PATHS)
def test_file_with_repeated_chunks_is_repaired(tmp_path, path):
    # As left by earlier versions.
    checkpoint = tmp_path / "c.bin"
    _run(path, checkpoint)
    data = checkpoint.read_bytes()
    checkpoint.write_bytes(data + data)

    _assert_complete(_run(path, checkpoint))
    _assert_complete(_read(checkpoint))


@pytest.mark.parametrize("first, second", [
    ("sequential", "thread"), ("thread", "sequential"),
])
def test_result_without_its_progress_file_is_not_deleted(
    tmp_path, first, second
):
    # The two paths keep separate progress files for one result file.
    checkpoint = tmp_path / "c.bin"
    _run(first, checkpoint)
    before = checkpoint.read_bytes()

    with pytest.raises(ValueError, match="does not describe"):
        _run(second, checkpoint)
    assert checkpoint.read_bytes() == before
    _assert_complete(_run(first, checkpoint))


@pytest.mark.parametrize("first, second", [
    ("sequential", "thread"), ("thread", "sequential"),
])
@pytest.mark.parametrize("chunk_size", [4, DIM], ids=["many", "one chunk"])
@pytest.mark.parametrize("records", [[], [3], [0, 1, 2]])
def test_foreign_progress_file_does_not_delete_a_result(
    tmp_path, first, second, chunk_size, records
):
    # The second path finds a progress file of its own, left from an
    # earlier use of the same name, next to a result of the first path.
    checkpoint = tmp_path / "c.bin"
    _run(first, checkpoint, chunk_size)
    # Make the order of the chunks differ from 0, 1, 2.
    if first == "thread" and chunk_size == 4:
        frames = [f for f in iter_checkpoint_chunks(checkpoint)]
        checkpoint.unlink()
        for index, x, z, c in frames[::-1]:
            fwht_module._append_checkpoint_frame(
                checkpoint, index, x, z, c, x.dtype
            )
    before = checkpoint.read_bytes()
    with open(str(checkpoint) + PROGRESS_SUFFIX[second], "wb") as f:
        for i in records:
            f.write(fwht_module._PROGRESS_RECORD.pack(i))

    if chunk_size == DIM and 0 in records:
        # The records do describe this file.
        _assert_complete(_run(second, checkpoint, chunk_size))
    else:
        with pytest.raises(ValueError, match="does not describe"):
            _run(second, checkpoint, chunk_size)
    assert checkpoint.read_bytes() == before


@pytest.mark.parametrize("path", PATHS)
def test_deleted_progress_file_does_not_delete_a_result(tmp_path, path):
    checkpoint = tmp_path / "c.bin"
    _run(path, checkpoint)
    before = checkpoint.read_bytes()
    (tmp_path / ("c.bin" + PROGRESS_SUFFIX[path])).unlink()
    with pytest.raises(ValueError, match="is missing"):
        _run(path, checkpoint)
    assert checkpoint.read_bytes() == before


@pytest.mark.parametrize("path", PATHS)
def test_interrupt_in_the_first_chunk(tmp_path, monkeypatch, path):
    checkpoint = tmp_path / "c.bin"

    def fail(*args):
        raise KeyboardInterrupt

    with monkeypatch.context() as m:
        m.setattr(fwht_module, "_append_progress_record", fail)
        with pytest.raises(KeyboardInterrupt):
            _run(path, checkpoint)
    assert checkpoint.stat().st_size > 0

    _assert_complete(_run(path, checkpoint))
    _assert_complete(_read(checkpoint))


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("stored", [True, False], ids=["new", "0.2.0"])
@pytest.mark.parametrize("other", [2, 3, 6, 8])
def test_other_chunk_size_is_refused(
    tmp_path, monkeypatch, path, stored, other
):
    checkpoint = tmp_path / "c.bin"
    _interrupt(path, checkpoint, monkeypatch, "unmarked")
    settings = tmp_path / "c.bin.settings.json"
    if not stored:
        settings.unlink()  # earlier versions did not write it

    with pytest.raises(ValueError, match="cannot resume.*chunk_size="):
        _run(path, checkpoint, chunk_size=other)

    # Nothing is lost: the right one still works.
    _assert_complete(_run(path, checkpoint))
    _assert_complete(_read(checkpoint))
    assert settings.exists()


@pytest.mark.parametrize("path", PATHS)
def test_other_atol_is_refused(tmp_path, monkeypatch, path):
    checkpoint = tmp_path / "c.bin"
    _interrupt(path, checkpoint, monkeypatch, "unmarked")
    with pytest.raises(ValueError, match="atol="):
        _run(path, checkpoint, atol=1e-3)


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("empty_chunks", [0, 2])
@pytest.mark.parametrize("other", [2, 3, 5, 8, DIM])
def test_old_file_with_terms_in_the_first_chunk_only(
    tmp_path, path, empty_chunks, other
):
    checkpoint = tmp_path / "c.bin"
    _run(path, checkpoint)
    frames = {f[0]: f for f in iter_checkpoint_chunks(checkpoint)}
    checkpoint.unlink()
    (tmp_path / "c.bin.settings.json").unlink()
    index, x, z, c = frames[0]
    fwht_module._append_checkpoint_frame(checkpoint, 0, x, z, c, x.dtype)
    progress = tmp_path / ("c.bin" + PROGRESS_SUFFIX[path])
    progress.write_bytes(bytes(8))
    for i in range(1, empty_chunks + 1):
        fwht_module._append_checkpoint_frame(
            checkpoint, i, x[:0], z[:0], c[:0], x.dtype
        )
        fwht_module._append_progress_record(progress, i)

    with pytest.raises(ValueError, match="do not match chunk_size="):
        _run(path, checkpoint, chunk_size=other)
    if empty_chunks:
        return
    _assert_complete(_run(path, checkpoint))
    _assert_complete(_read(checkpoint))


@pytest.mark.parametrize("executor", ["thread", "process"])
def test_default_chunk_size_is_taken_from_the_checkpoint(
    tmp_path, monkeypatch, executor
):
    # The automatic choice depends on the workers and the memory.
    checkpoint = tmp_path / "c.bin"
    _interrupt(executor, checkpoint, monkeypatch, "unmarked")
    monkeypatch.setattr(
        fwht_module, "_recommended_parallel_chunk_size", lambda *a, **k: 7
    )
    _assert_complete(_run(executor, checkpoint, chunk_size=None))
    _assert_complete(_read(checkpoint))


def test_default_chunk_size_of_the_labelled_function(tmp_path, monkeypatch):
    checkpoint = tmp_path / "c.bin"
    _interrupt("process", checkpoint, monkeypatch, "unmarked")
    monkeypatch.setattr(
        fwht_module, "_recommended_parallel_chunk_size", lambda *a, **k: 7
    )
    _assert_complete([
        item
        for terms in fwht_module.parallel_decompose(
            _operator(), n_workers=2, checkpoint_path=checkpoint
        )
        for item in terms.items()
    ])


@pytest.mark.parametrize("path", PATHS)
def test_unreadable_settings_are_reported(tmp_path, path):
    checkpoint = tmp_path / "c.bin"
    _run(path, checkpoint)
    settings = tmp_path / "c.bin.settings.json"
    settings.write_text("{")
    with pytest.raises(ValueError, match="not readable"):
        _run(path, checkpoint)
    settings.unlink()
    _assert_complete(_run(path, checkpoint))


@pytest.mark.parametrize("path", PATHS)
def test_settings_of_a_deleted_checkpoint_do_not_matter(tmp_path, path):
    checkpoint = tmp_path / "c.bin"
    _run(path, checkpoint)
    checkpoint.unlink()
    _assert_complete(_run(path, checkpoint, chunk_size=8))
    _assert_complete(_read(checkpoint))
    _assert_complete(_run(path, checkpoint, chunk_size=8))
