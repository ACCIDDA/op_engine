"""Illustrate frozen CPU costs and independently verify raw states."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import shutil
from pathlib import Path

import numpy as np

import op_engine
from examples.illustration_artifacts import IllustrationData, build_artifacts

ROOT = Path(__file__).parents[1]
ASSETS = ROOT / "docs/assets/replay-lifecycle"


def _require(condition: bool) -> None:  # noqa: FBT001 -- validation predicate
    if not condition:
        msg = "Incomplete or inconsistent lifecycle control"
        raise ValueError(msg)


def _nonnegative(values: list[float]) -> None:
    _require(bool(np.all(np.isfinite(values)) and np.all(np.asarray(values) >= 0)))


def read_control(directory: Path) -> IllustrationData:  # noqa: PLR0914, PLR0915 -- complete fixture checks
    """Verify full raw registries and independent references before plotting.

    Returns:
        Validated lifecycle table and the exact frozen plot inputs.

    Raises:
        ValueError: Source identity, timing or attempt registries are incomplete.
    """
    plan = json.loads((directory / "plan.json").read_text())
    producer = ROOT / "benchmarks/replay_lifecycle.py"
    if hashlib.sha256(producer.read_bytes()).hexdigest() != plan["source_sha256"]:
        msg = "Frozen lifecycle run belongs to another producer source"
        raise ValueError(msg)
    runtime_root = Path(op_engine.__file__).parent
    sources = {
        str(path.relative_to(runtime_root)): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(runtime_root.rglob("*.py"))
    }
    _require(plan["engine_sources"] == sources)
    _require(bool(plan["devices"]) and set(plan["devices"]) == {"cpu"})
    rates = np.asarray(plan["rates"])
    np.testing.assert_array_equal(rates, np.tile([0.5, 5.0, 1.0, 50.0], 4))
    discoveries = json.loads((directory / "discovery.json").read_text())
    policies = json.loads((directory / "policies.json").read_text())
    _require(len(discoveries) == 16)
    _require(
        [row["policy"] for row in policies]
        == ["scalar", "chunks_of_two", "buckets_by_exact_step_count"]
    )
    _require(plan["warm_repeats"] == 3)
    expected = np.stack((np.exp(-rates), 1 - np.exp(-rates)), axis=1)[..., None]
    for index, row in enumerate(discoveries):
        _require(row["index"] == index and row["status"] == "completed")
        _require(row["rate"] == rates[index])
        _nonnegative([row["seconds"]])
        with np.load(directory / f"mesh-{index}.npz") as mesh:
            _require(len(mesh["steps"]) == row["steps"])
            _require(bool(np.all(mesh["steps"] > 0)))
            np.testing.assert_allclose(np.sum(mesh["steps"]), 1.0, atol=1e-14)
            np.testing.assert_allclose(
                mesh["starts"], np.r_[0.0, np.cumsum(mesh["steps"])[:-1]]
            )
    rows = [
        "| Policy | Groups | Warm execution (ms) | Lower + compile (ms) | Error |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    components = []
    for policy in policies:
        _require(policy["status"] == "completed")
        indices = [i for group in policy["groups"] for i in group]
        _require(sorted(indices) == list(range(len(rates))))
        measurements = policy["measurements"]
        _require([row["indices"] for row in measurements] == policy["groups"])
        expected_groups = {
            "scalar": 16,
            "chunks_of_two": 8,
            "buckets_by_exact_step_count": 4,
        }
        _require(len(measurements) == expected_groups[policy["policy"]])
        for row in measurements:
            _nonnegative([
                row[key]
                for key in (
                    "input_transfer_seconds",
                    "lowering_seconds",
                    "compilation_seconds",
                    "first_execution_seconds",
                    "return_transfer_seconds",
                    "process_peak_rss_bytes",
                )
            ])
            _require(len(row["warm_execution_seconds"]) == 3)
            _nonnegative(row["warm_execution_seconds"])
            _require(row["steps_each"] == discoveries[row["indices"][0]]["steps"])
            _require(len({discoveries[i]["steps"] for i in row["indices"]}) == 1)
            _require(row["indices"] in policy["groups"])
        with np.load(directory / f"{policy['policy']}.npz") as values:
            np.testing.assert_allclose(values["output"], expected, rtol=0, atol=2e-6)
            np.testing.assert_allclose(values["analytic"], expected, rtol=0, atol=1e-14)
            np.testing.assert_allclose(values["scipy"], expected, rtol=0, atol=1e-10)
            np.testing.assert_allclose(
                policy["maximum_error"],
                np.max(np.abs(values["output"] - expected)),
                rtol=1e-6,
                atol=1e-14,
            )
            for group_index, row in enumerate(measurements):
                with np.load(
                    directory / f"{policy['policy']}-group-{group_index}.npz"
                ) as group:
                    np.testing.assert_array_equal(group["indices"], row["indices"])
                    np.testing.assert_array_equal(
                        group["output"], values["output"][row["indices"]]
                    )
            references = json.loads(
                (directory / f"{policy['policy']}-references.json").read_text()
            )
            _require(
                len(references) == 16 and all(ref["success"] for ref in references)
            )
            for index in range(16):
                with np.load(
                    directory / f"{policy['policy']}-reference-{index}.npz"
                ) as ref:
                    _require(ref["t"][-1] == 1.0)
                    np.testing.assert_array_equal(
                        ref["y"][:, -1], values["scipy"][index, :, 0]
                    )
        warm = sum(
            float(np.median(row["warm_execution_seconds"])) for row in measurements
        )
        compile_time = sum(
            row["lowering_seconds"] + row["compilation_seconds"] for row in measurements
        )
        transfer = sum(
            row["input_transfer_seconds"] + row["return_transfer_seconds"]
            for row in measurements
        )
        first = sum(row["first_execution_seconds"] for row in measurements)
        components.append([compile_time, transfer, first, warm])
        rows.append(
            f"| {policy['policy']} | {len(measurements)} | {1000 * warm:.3f} | "
            f"{1000 * compile_time:.1f} | {policy['maximum_error']:.2g} |"
        )
    refusal = json.loads((directory / "numerical-refusal.json").read_text())
    refresh = json.loads((directory / "refresh.json").read_text())
    _require(refusal["status"] == "numerical_refusal")
    with np.load(directory / "refresh.npz") as raw:
        reference = np.array([[np.exp(-50.0)], [1 - np.exp(-50.0)]])
        np.testing.assert_allclose(raw["analytic"], reference, rtol=0, atol=1e-14)
        np.testing.assert_allclose(
            refresh["old_mesh_error"], np.max(np.abs(raw["reused"] - reference))
        )
        np.testing.assert_allclose(
            refresh["refreshed_error"], np.max(np.abs(raw["refreshed"] - reference))
        )
        _require(len(raw["old_steps"]) == refresh["old_steps"])
        _require(len(raw["fresh_steps"]) == refresh["fresh_steps"])
    _require(refresh["old_mesh_error"] > 2e-6 and refresh["refreshed_error"] <= 2e-6)
    return IllustrationData(
        "\n".join(rows) + "\n",
        {
            "steps": [row["steps"] for row in discoveries],
            "policies": [row["policy"] for row in policies],
            "cost_seconds": components,
            "shared_discovery_seconds": sum(row["seconds"] for row in discoveries),
        },
    )


def _render(directory: Path, values: dict[str, object]) -> None:
    mpl = importlib.import_module("matplotlib")
    mpl.use("Agg")
    plt = importlib.import_module("matplotlib.pyplot")
    plt.rcParams.update({"svg.hashsalt": "engine-replay-lifecycle", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), layout="constrained")
    axes[0].bar(np.arange(len(values["steps"])), values["steps"], color="#24678e")
    axes[0].set(
        xlabel="Original trajectory index",
        ylabel="Accepted steps",
        title="Each lane keeps its own mesh",
    )
    costs = 1000 * np.asarray(values["cost_seconds"])
    bottom = np.zeros(3)
    for column, (label, color) in enumerate(
        zip(
            ("Lower + compile", "Transfers", "First execution", "Warm execution"),
            ("#24678e", "#de9b37", "#8f598f", "#258879"),
            strict=True,
        )
    ):
        axes[1].bar(
            np.arange(3), costs[:, column], bottom=bottom, label=label, color=color
        )
        bottom += costs[:, column]
    axes[1].set(
        xticks=np.arange(3),
        xticklabels=("Scalar", "Chunks ≤2", "Exact-count buckets"),
        ylabel="Sum over groups (ms)",
        title="Lifecycle costs in one shared process",
    )
    axes[1].legend(frameon=False, fontsize=8)
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
    fig.savefig(directory / "figure.svg", metadata={"Date": None})
    fig.savefig(
        directory / "figure.pdf", metadata={"CreationDate": None, "ModDate": None}
    )
    plt.close(fig)


def main() -> None:
    """Freeze or check a complete retained native benchmark run."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--native-directory", type=Path)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.native_directory is not None:
        ASSETS.mkdir(parents=True, exist_ok=True)
        for path in args.native_directory.iterdir():
            if path.suffix in {".json", ".npz"}:
                shutil.copyfile(path, ASSETS / path.name)
    content = read_control(ASSETS)
    build_artifacts(
        ASSETS,
        content,
        [
            Path(__file__),
            ROOT / "benchmarks/replay_lifecycle.py",
            *sorted(
                path
                for path in ASSETS.iterdir()
                if path.suffix in {".json", ".npz"}
                and path.name not in {"manifest.json", "data.json"}
            ),
        ],
        lambda output: _render(output, dict(content.values)),
        check=args.check,
    )


if __name__ == "__main__":
    main()
