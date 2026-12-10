"""Plot the retained equilibrium control; never substitute accuracy for status."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


def main(directory: Path, output: Path) -> None:
    """Plot state and sensitivity errors from a completed five-case receipt.

    Output creation is exclusive; existing files are refused.

    Raises:
        ValueError: The source receipt is incomplete or unsuccessful.
    """
    qualification = json.loads((directory / "qualification.json").read_text())
    rows = json.loads((directory / "rows.json").read_text())
    if qualification != {"planned": 5, "recorded": 5, "passed": True}:
        msg = "Plot requires the complete successful control receipt"
        raise ValueError(msg)
    expected = [
        "primal-adaptive",
        "augmented-adaptive",
        "frozen-17",
        "frozen-65",
        "frozen-129",
    ]
    if (
        not isinstance(rows, list)
        or any(not isinstance(row, dict) for row in rows)
        or [row.get("case") for row in rows] != expected
        or any(
            row.get("control_passed") is not True
            or row.get("successful") is not True
            or row.get("derivative_paths_successful") is not True
            or not all(
                isinstance(row.get(field), (int, float))
                and not isinstance(row.get(field), bool)
                and np.isfinite(row[field])
                and row[field] >= 0
                for field in ("state_error", "sensitivity_absolute_error")
            )
            for row in rows
        )
    ):
        msg = "Plot requires all five distinct successful controls and finite errors"
        raise ValueError(msg)
    names = [row["case"].replace("-", "\n") for row in rows]
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.5), layout="constrained")
    positions = np.arange(len(rows))
    for axis, field, title in zip(
        axes,
        ("state_error", "sensitivity_absolute_error"),
        ("Nominal state error", "Sensitivity error"),
        strict=True,
    ):
        axis.scatter(positions, [row[field] for row in rows])
        axis.set_xticks(positions, names, fontsize=8)
        values = [row[field] for row in rows]
        if field == "state_error" and not any(values):
            axis.set_ylim(-1e-12, 1e-10)
            axis.set_yticks([0])
            axis.text(
                0.5,
                0.6,
                "All five state errors are zero",
                transform=axis.transAxes,
                ha="center",
            )
        else:
            axis.set_yscale("symlog", linthresh=1e-10)
            axis.set_ylim(0, max(values) * 2)
            axis.set_yticks([0, 1e-8, 1e-5, 1e-2, 1e1, 1e3])
        axis.set_ylabel("Maximum absolute error")
        axis.set_title(title)
        axis.grid(axis="y", alpha=0.25)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as stream:
        figure.savefig(
            stream,
            format=output.suffix.lstrip("."),
            metadata={"Creator": "benchmarks.plot_equilibrium"},
        )
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("output", type=Path)
    arguments = parser.parse_args()
    main(arguments.directory, arguments.output)
