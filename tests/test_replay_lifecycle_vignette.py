"""Independent controls for the frozen lifecycle vignette's failure contracts."""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import pytest

import benchmarks.replay_lifecycle as lifecycle
import op_engine
from benchmarks.replay_lifecycle import discover
from examples.illustrate_replay_lifecycle import read_control

ASSETS = Path(__file__).parents[1] / "docs/assets/replay-lifecycle"


def test_discovery_retains_native_budget_refusal() -> None:
    """A finite step budget cannot silently return an incomplete trajectory."""
    with pytest.raises(RuntimeError, match="Exceeded max_steps"):
        discover(50.0, max_steps=1)


def test_changed_original_indices_are_refused(tmp_path: Path) -> None:
    """Duplicating a lane cannot stand in for a complete restored cohort."""
    root = tmp_path / "assets"
    shutil.copytree(ASSETS, root)
    file = root / "policies.json"
    rows = json.loads(file.read_text())
    rows[0]["groups"][0][0] = 1
    file.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Incomplete"):
        read_control(root)


def test_changed_raw_state_fails_independent_reference(tmp_path: Path) -> None:
    """An unchanged report cannot validate corrupted raw numerical states."""
    root = tmp_path / "assets"
    shutil.copytree(ASSETS, root)
    # Retarget only this disposable adversarial fixture's source guard so the
    # independent raw-state check is reached after a normal source edit. The
    # frozen measured asset and its original source identity remain unchanged.
    plan_file = root / "plan.json"
    plan = json.loads(plan_file.read_text())
    runtime_root = Path(op_engine.__file__).parent
    plan["engine_sources"] = {
        str(path.relative_to(runtime_root)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(runtime_root.rglob("*.py"))
    }
    plan_file.write_text(json.dumps(plan))
    file = root / "scalar.npz"
    with np.load(file) as raw:
        output, analytic, scipy = raw["output"], raw["analytic"], raw["scipy"]
    output[0, 0, 0] += 0.01
    np.savez(file, output=output, analytic=analytic, scipy=scipy)
    with pytest.raises(AssertionError):
        read_control(root)


@pytest.mark.parametrize(
    "damage", ["policy", "measurement", "negative_time", "warm_count"]
)
def test_incomplete_or_invalid_measurements_refused(
    tmp_path: Path, damage: str
) -> None:
    """Missing work cannot appear as zero cost in the picture."""
    root = tmp_path / "assets"
    shutil.copytree(ASSETS, root)
    file = root / "policies.json"
    rows = json.loads(file.read_text())
    if damage == "policy":
        rows.pop()
    elif damage == "measurement":
        rows[0]["measurements"].pop()
    elif damage == "negative_time":
        rows[0]["measurements"][0]["compilation_seconds"] = -1
    else:
        rows[0]["measurements"][0]["warm_execution_seconds"] = []
    file.write_text(json.dumps(rows))
    with pytest.raises(ValueError, match="Incomplete"):
        read_control(root)


def test_late_reference_fault_keeps_earlier_native_result(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later solver fault cannot erase an earlier native reference."""
    original = lifecycle.solve_ivp
    calls = 0

    def callback(*args: object, **kwargs: object) -> object:
        nonlocal calls
        calls += 1
        if calls == 2:
            msg = "manufactured late reference fault"
            raise RuntimeError(msg)
        return original(*args, **kwargs)

    monkeypatch.setattr(lifecycle, "solve_ivp", callback)
    with pytest.raises(RuntimeError, match="late reference fault"):
        lifecycle.reference_states(tmp_path, "adverse")
    with np.load(tmp_path / "adverse-reference-0.npz") as raw:
        assert raw["t"][-1] == 1
        np.testing.assert_allclose(
            raw["y"][:, -1], [np.exp(-0.5), 1 - np.exp(-0.5)], atol=1e-10
        )
    rows = json.loads((tmp_path / "adverse-references.json").read_text())
    assert rows[0]["state"] == "completed"
    assert rows[1]["state"] == "fault"
    assert len([row for row in rows if row["state"] == "planned"]) == 14


def test_fresh_discovery_fault_keeps_old_mesh_and_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Refresh failure cannot erase the adverse reused-mesh result."""

    def discover(rate: float) -> tuple[np.ndarray, np.ndarray, float]:
        if rate == 50.0:
            msg = "manufactured fresh discovery fault"
            raise RuntimeError(msg)
        return np.array([0.0]), np.array([1.0]), 0.01

    monkeypatch.setattr(lifecycle, "discover", discover)
    monkeypatch.setattr(lifecycle, "_driver", lambda *_args: np.array([[4.0], [-3.0]]))
    with pytest.raises(RuntimeError, match="fresh discovery fault"):
        lifecycle.refresh_control(tmp_path, object())
    with np.load(tmp_path / "refresh-old-mesh.npz") as raw:
        np.testing.assert_array_equal(raw["steps"], [1.0])
    with np.load(tmp_path / "refresh-old-state.npz") as raw:
        np.testing.assert_array_equal(raw["reused"], [[4.0], [-3.0]])
