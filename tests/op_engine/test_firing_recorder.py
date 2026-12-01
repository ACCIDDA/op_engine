"""Accepted counts agree with passive counters and preserve seeded paths."""

from __future__ import annotations

from typing import cast

import numpy as np
import pytest

from op_engine import (
    Array,
    DirectSSAConfig,
    DirectSSASolver,
    FiringRecorder,
    ModelCore,
    SSASample,
    TauLeapingConfig,
    TauLeapingSolver,
)


def test_counts_match_passive_rows_with_replenishment_and_forcing() -> None:
    """State differences miss incidence; selected counts match passive rows."""
    matrix = np.array([[-1.0, 0.0, 1.0], [1.0, -1.0, 0.0], [0.0, 1.0, -1.0]])
    initial = np.array([[90.0, 70.0], [10.0, 20.0], [0.0, 10.0]])
    times = np.array([0.0, 0.75, 2.0, 2.5, 7.0])

    def propensity(time: float, state: Array) -> Array:
        s, i, r = np.asarray(state)[:3]
        beta = 0.5 if time < 2.0 else 0.2
        return cast("Array", np.stack((beta * s * i / (s + i + r), 0.2 * i, 0.3 * r)))

    histories = []
    recorder = FiringRecorder((0, 2))
    for passive, record in [(False, None), (False, recorder), (True, None)]:
        stoich = (
            np.vstack((matrix, [[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]))
            if passive
            else matrix
        )
        start = np.vstack((initial, np.zeros((2, 2)))) if passive else initial
        core = ModelCore(stoich.shape[0], 2, times)
        core.set_initial_state(cast("Array", start))
        result = DirectSSASolver(core, cast("Array", stoich)).run(
            propensity,
            rng=np.random.default_rng(3),
            config=DirectSSAConfig(forcing_breakpoints=(2.0,)),
            recorder=record,
        )
        assert result is None
        histories.append(np.asarray(core.state_array).copy())
    np.testing.assert_array_equal(histories[0], histories[1])
    np.testing.assert_array_equal(histories[0], histories[2][:, :3])
    np.testing.assert_array_equal(recorder.counts, np.diff(histories[2][:, 3:], axis=0))
    np.testing.assert_array_equal(recorder.cumulative, histories[2][:, 3:])
    assert recorder.channel_indices == (0, 2)
    assert not recorder.counts.flags.writeable


def test_output_ties_count_and_forcing_ties_discard() -> None:
    """An accepted output-time event is counted; a forcing-time candidate is not."""
    samples = iter((0.5, 0.5, 0.25, 10.0))

    def sampler(total: Array, probabilities: Array, draw: int) -> SSASample:
        del total, probabilities, draw
        return SSASample(
            cast("Array", np.asarray(next(samples))), cast("Array", np.asarray(0))
        )

    core = ModelCore(1, 1, np.array([0.0, 0.5, 1.0, 2.0]))
    core.set_initial_state(cast("Array", np.zeros((1, 1))))
    recorder = FiringRecorder()
    DirectSSASolver(core, cast("Array", np.ones((1, 1)))).run(
        lambda _t, _y: cast("Array", np.ones((1, 1))),
        sampler,
        config=DirectSSAConfig(forcing_breakpoints=(1.0,)),
        recorder=recorder,
    )
    np.testing.assert_array_equal(recorder.counts[:, 0, 0], [1, 0, 1])
    np.testing.assert_array_equal(np.asarray(core.state_array)[:, 0, 0], [0, 1, 1, 2])


def test_absorbing_run_resets_recorder() -> None:
    """Reusing a recorder replaces its history, including absorbing intervals."""
    recorder = FiringRecorder((0,))
    recorder.start(1, (1, 1), 0)
    recorder.record(0, 0)
    core = ModelCore(1, 1, np.array([0.0, 1.0, 2.0]))
    core.set_initial_state(cast("Array", np.zeros((1, 1))))
    DirectSSASolver(core, cast("Array", np.ones((1, 1)))).run(
        lambda _t, _y: cast("Array", np.zeros((1, 1))),
        rng=np.random.default_rng(1),
        recorder=recorder,
    )
    np.testing.assert_array_equal(recorder.counts, np.zeros((2, 1, 1)))


@pytest.mark.parametrize("channels", [(True,), (-1,), (0, 0), (1.5,)])
def test_invalid_channel_selections(channels: tuple[int, ...]) -> None:
    """Invalid selections fail before recording can silently target a wrong row."""
    with pytest.raises(ValueError, match="channels"):
        FiringRecorder(channels)


def test_out_of_range_selection_and_unstarted_access() -> None:
    """A layout validates the channel range, and absent records are explicit."""
    recorder = FiringRecorder((2,))
    with pytest.raises(RuntimeError, match="not started"):
        _ = recorder.counts
    with pytest.raises(ValueError, match="outside"):
        recorder.start(1, (2, 1), 0)


def test_record_counts_preserves_channel_order_and_batch_coordinates() -> None:
    """Bulk accepted counts use the same selected-channel and batch layout."""
    recorder = FiringRecorder((2, 0))
    recorder.start(2, (2, 3, 2), 1)
    counts = np.arange(12, dtype=np.int64).reshape(2, 3, 2)
    recorder.record_counts(0, cast("Array", counts))
    recorder.record_counts(0, cast("Array", counts))
    np.testing.assert_array_equal(recorder.counts[0, 0], 2 * counts[:, 2, :])
    np.testing.assert_array_equal(recorder.counts[0, 1], 2 * counts[:, 0, :])
    np.testing.assert_array_equal(recorder.counts[1], 0)


def test_record_counts_rejects_invalid_values_and_overflow() -> None:
    """Invalid or overflowing batches cannot partially mutate a record."""
    recorder = FiringRecorder()
    recorder.start(1, (2, 1), 0)
    with pytest.raises(ValueError, match="finite non-negative integers"):
        recorder.record_counts(0, cast("Array", np.array([[2.0], [-1.0]])))
    np.testing.assert_array_equal(recorder.counts, 0)
    recorder.record_counts(
        0, cast("Array", np.array([[np.iinfo(np.int64).max], [0]], dtype=np.int64))
    )
    with pytest.raises(RuntimeError, match="int64 capacity"):
        recorder.record_counts(0, cast("Array", np.ones((2, 1), dtype=np.int64)))
    np.testing.assert_array_equal(recorder.counts[0, :, 0], [np.iinfo(np.int64).max, 0])


def test_cumulative_counts_reject_overflow_across_intervals() -> None:
    """Cumulative results fail visibly instead of wrapping across intervals."""
    recorder = FiringRecorder()
    recorder.start(2, (1, 1), 0)
    recorder.record_counts(
        0, cast("Array", np.full((1, 1), np.iinfo(np.int64).max, dtype=np.int64))
    )
    recorder.record_counts(1, cast("Array", np.ones((1, 1), dtype=np.int64)))
    with pytest.raises(RuntimeError, match="Cumulative firing count exceeds int64"):
        _ = recorder.cumulative


@pytest.mark.parametrize("value", [float("nan"), float("inf"), 0.5, -1.0])
def test_record_counts_rejects_nonfinite_negative_or_fractional(value: float) -> None:
    """Malformed selected counts cannot enter the sidecar."""
    recorder = FiringRecorder()
    recorder.start(1, (1, 1), 0)
    with pytest.raises(ValueError, match="finite non-negative integers"):
        recorder.record_counts(0, cast("Array", np.asarray([[value]])))
    np.testing.assert_array_equal(recorder.counts, 0)


@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_record_counts_accepts_eager_native_arrays(backend: str) -> None:
    """Host-side diagnostics accept eager arrays from supported CPU namespaces."""
    if backend == "jax":
        xp = pytest.importorskip("jax.numpy")
        values = xp.asarray([[2.0], [3.0]])
    elif backend == "torch":
        xp = pytest.importorskip("torch")
        values = xp.tensor([[2.0], [3.0]])
    else:
        values = np.asarray([[2.0], [3.0]])
    recorder = FiringRecorder((1,))
    recorder.start(1, (2, 1), 0)
    recorder.record_counts(0, cast("Array", values))
    np.testing.assert_array_equal(recorder.counts[:, 0, 0], [3])


def test_fixed_tau_records_accepted_firings_without_changing_trajectory() -> None:
    """Accepted leap counts reproduce source-only population changes per interval."""
    times = np.asarray([0.0, 0.5, 2.0])
    recorder = FiringRecorder()
    results = []
    for selected in (None, recorder):
        core = ModelCore(1, 1, times)
        core.set_initial_state(cast("Array", np.zeros((1, 1))))
        TauLeapingSolver(core, cast("Array", np.ones((1, 1)))).run(
            lambda _time, _state: cast("Array", np.full((1, 1), 5.0)),
            rng=np.random.default_rng(42),
            config=TauLeapingConfig(max_step=0.25),
            recorder=selected,
        )
        results.append(np.asarray(core.state_array).copy())
    np.testing.assert_array_equal(results[0], results[1])
    np.testing.assert_array_equal(
        recorder.counts[:, 0, 0], np.diff(results[1][:, 0, 0])
    )
    assert recorder.counts.sum() > 0


def test_fixed_tau_does_not_record_rejected_negative_leap() -> None:
    """A leap rejected for negative population must not enter the sidecar."""
    core = ModelCore(2, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(cast("Array", np.asarray([[1.0], [0.0]])))
    recorder = FiringRecorder()
    with pytest.raises(RuntimeError, match="negative population"):
        TauLeapingSolver(core, cast("Array", np.asarray([[-1], [1]]))).run(
            lambda _time, _state: cast("Array", np.ones((1, 1))),
            lambda _mean, _index: cast("Array", np.full((1, 1), 10.0)),
            recorder=recorder,
        )
    np.testing.assert_array_equal(recorder.counts, 0)
