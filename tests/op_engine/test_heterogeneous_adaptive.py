"""Manufactured trajectory attempts retain actual schedules, costs and refusals."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import numpy as np
import pytest

from benchmarks.heterogeneous_adaptive import comparison, run_group
from op_engine import CoreSolver

if TYPE_CHECKING:
    from pathlib import Path


def test_shared_independent_chunks_and_order_controls(tmp_path: Path) -> None:
    """Analytic/independent-reference controls retain every planned group."""
    directory = tmp_path / "controls"
    comparison(directory)
    rows = json.loads((directory / "attempts.json").read_text())
    assert len(rows) == 47
    assert any(row["status"] == "numerical_refusal" for row in rows)
    assert all(row["rhs_batch_calls"] > 0 for row in rows)
    assert all(row["execution_seconds"] >= 0 for row in rows)
    for row in rows:
        assert row["rhs_lane_evaluations"] == row["rhs_batch_calls"] * len(row["rates"])
        if row["status"] == "numerical_refusal":
            assert row["accepted_shared_steps"] is None
            assert row["partial_accepted_steps"] is None
    with pytest.raises(FileExistsError):
        comparison(directory)


def test_unexpected_runtime_fault_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    """Programming faults cannot be reclassified as numerical refusals."""

    def fault(*_args: object, **_kwargs: object) -> None:
        message = "unrelated programming fault"
        raise RuntimeError(message)

    monkeypatch.setattr(CoreSolver, "run", fault)
    with pytest.raises(RuntimeError, match="unrelated programming fault"):
        run_group(np.asarray([0.5]))


@pytest.mark.parametrize("failure", ["refusal", "accuracy", "fault"])
def test_early_failure_retains_planned_attempts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Numerical failures continue; faults retain the manifest and propagate."""
    original = run_group
    calls = 0

    def injected(rates: np.ndarray, *, max_steps: int = 10000) -> tuple:
        nonlocal calls
        calls += 1
        if calls == 1 and failure == "fault":
            message = "injected programming fault"
            raise RuntimeError(message)
        history, record = original(rates, max_steps=max_steps)
        if calls == 1:
            if failure == "refusal":
                history = None
                record.update(
                    status="numerical_refusal",
                    reason="injected",
                    accepted_shared_steps=None,
                )
            elif failure == "accuracy":
                history += 0.1
        return history, record

    monkeypatch.setattr("benchmarks.heterogeneous_adaptive.run_group", injected)
    directory = tmp_path / failure
    with pytest.raises(RuntimeError):
        comparison(directory)
    plan = json.loads((directory / "plan.json").read_text())
    assert len(plan["attempts"]) == 47
    if failure == "fault":
        assert calls == 1
        assert (directory / "fault.json").exists()
    else:
        rows = json.loads((directory / "attempts.json").read_text())
        assert len(rows) == calls == 47
        assert not rows[0]["qualification_pass"]
        assert not json.loads((directory / "qualification.json").read_text())["passed"]
        if failure == "accuracy":
            assert rows[0]["accuracy_status"] == "failed"
            assert (directory / f"{rows[0]['attempt_id']}.npy").exists()


@pytest.mark.parametrize("failure", ["accuracy", "fault"])
def test_reference_failure_retains_raw_evidence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, failure: str
) -> None:
    """Independent reference failures retain native output or fault receipts."""
    from benchmarks.heterogeneous_adaptive import solve_ivp  # noqa: PLC0415

    def injected(*args: object, **kwargs: object) -> object:
        if failure == "fault":
            message = "injected reference fault"
            raise RuntimeError(message)
        result = solve_ivp(*args, **kwargs)
        result.y += 0.1
        return result

    monkeypatch.setattr("benchmarks.heterogeneous_adaptive.solve_ivp", injected)
    directory = tmp_path / failure
    with pytest.raises(RuntimeError):
        comparison(directory)
    assert len(json.loads((directory / "plan.json").read_text())["attempts"]) == 47
    if failure == "fault":
        assert (directory / "independent-reference-0.fault.json").exists()
    else:
        for index in range(4):
            assert (directory / f"independent-reference-{index}-states.npy").exists()
            receipt = json.loads(
                (directory / f"independent-reference-{index}.json").read_text()
            )
            assert not receipt["accuracy_passed"]
