"""Refuse incomplete or stale plot inputs without writing misleading artifacts."""

from __future__ import annotations

import json
from typing import TYPE_CHECKING

import pytest

from benchmarks.plot_equilibrium import main

if TYPE_CHECKING:
    from pathlib import Path


@pytest.mark.parametrize("fault", ["missing", "duplicate", "failed", "nonfinite"])
def test_plot_refuses_invalid_control_rows(tmp_path: Path, fault: str) -> None:
    """A successful summary cannot hide incomplete or unsuccessful raw rows."""
    names = [
        "primal-adaptive",
        "augmented-adaptive",
        "frozen-17",
        "frozen-65",
        "frozen-129",
    ]
    rows = [
        {
            "case": name,
            "control_passed": True,
            "successful": True,
            "derivative_paths_successful": True,
            "state_error": 0.0,
            "sensitivity_absolute_error": 1.0,
        }
        for name in names
    ]
    if fault == "missing":
        rows.pop()
    elif fault == "duplicate":
        rows[-1]["case"] = names[0]
    elif fault == "failed":
        rows[0]["control_passed"] = False
    else:
        rows[0]["state_error"] = float("nan")
    (tmp_path / "qualification.json").write_text(
        json.dumps({"planned": 5, "recorded": 5, "passed": True})
    )
    (tmp_path / "rows.json").write_text(json.dumps(rows))
    output = tmp_path / "plot.svg"
    with pytest.raises(ValueError, match="five distinct successful controls"):
        main(tmp_path, output)
    assert not output.exists()
