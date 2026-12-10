"""Retain compiler-to-Diffrax equilibrium sensitivity controls on CPU.

Run with ``JAX_PLATFORMS=cpu python -m benchmarks.compiled_adaptive --directory NEW``.
This is numerical qualification, not a performance benchmark or controller.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from importlib.metadata import version
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.typing import NDArray


def _write(path: Path, value: object) -> None:
    """Retain finite JSON metadata without changing raw native arrays."""
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def _functions(name: str) -> tuple[Callable[..., Any], Callable[..., Any]]:
    """Bind one case's native solve and derivative function factory.

    Returns:
        Caller-owned solve and state-function factory with fixed numerical policy.
    """
    import diffrax as d  # noqa: PLC0415 - optional recipe
    import jax.numpy as jnp  # noqa: PLC0415 - optional recipe
    from op_system import compile_spec  # noqa: PLC0415 - optional producer

    from op_engine.diffrax import compiled_diffrax_term  # noqa: PLC0415

    equations = {"x": "a*x-x*y", "y": "-a*y+x*y"}
    augmented = name == "augmented-adaptive"
    terms = {
        **equations,
        **({"sx": "(a-y)*sx-x*sy+x", "sy": "y*sx+(x-a)*sy-y"} if augmented else {}),
    }
    compiled = compile_spec({"kind": "expr", "state": list(terms), "equations": terms})
    term = compiled_diffrax_term(compiled)
    initial = {key: jnp.asarray(1.0 if key in {"x", "y"} else 0.0) for key in terms}
    frozen = name.startswith("frozen-")
    controller = (
        d.StepTo(jnp.linspace(0, 10, int(name.rsplit("-", maxsplit=1)[-1])))
        if frozen
        else d.PIDController(rtol=1e-9, atol=1e-12)
    )

    def solve(a: object, adjoint: object) -> Any:  # noqa: ANN401 - native optional Solution
        return d.diffeqsolve(
            term,
            d.Dopri5(scan_kind="bounded"),
            t0=0.0,
            t1=10.0,
            dt0=None if frozen else 10.0,
            y0=initial,
            args={"a": a},
            stepsize_controller=controller,
            saveat=d.SaveAt(t1=True),
            adjoint=adjoint,
            max_steps=512,
            throw=False,
        )

    def function(adjoint: object) -> Callable[..., Any]:
        def values(a: object) -> object:
            result = solve(a, adjoint)
            return jnp.stack([result.ys[key][-1] for key in ("x", "y")]), (
                result.result,
                result.stats,
            )

        return values

    return solve, function


def _independent_reference(directory: Path, expected: NDArray[np.float64]) -> None:
    """Retain and check independent continuous-sensitivity reference outputs.

    Raises:
        RuntimeError: The independent solve or analytic agreement fails.
    """
    from scipy.integrate import solve_ivp  # noqa: PLC0415 - independent reference

    def reference(_time: float, values: NDArray[np.float64]) -> list[float]:
        x, y, sx, sy = values
        return [
            x - x * y,
            -y + x * y,
            (1 - y) * sx - x * sy + x,
            y * sx + (x - 1) * sy - y,
        ]

    independent = solve_ivp(
        reference,
        (0, 10),
        [1, 1, 0, 0],
        method="DOP853",
        rtol=1e-11,
        atol=1e-13,
        t_eval=[0, 10],
    )
    np.savez(
        directory / "independent-reference.npz",
        times=independent.t,
        values=independent.y,
        expected=expected,
    )
    _write(
        directory / "independent-reference.json",
        {
            "success": independent.success,
            "status": independent.status,
            "message": independent.message,
            "nfev": independent.nfev,
        },
    )
    if not independent.success or not np.allclose(
        independent.y[2:, -1], expected, rtol=0, atol=1e-9
    ):
        message = "Independent augmented reference failed; raw outputs retained"
        raise RuntimeError(message)


def _state_error(result: Any) -> float | None:  # noqa: ANN401 - native Solution
    """Return finite nominal-state error, or an explicitly unavailable diagnostic."""
    values = np.asarray([result.ys[key][-1] for key in ("x", "y")])
    return float(np.max(np.abs(values - 1))) if np.all(np.isfinite(values)) else None


def _sensitivity_state_error(
    name: str,
    result: Any,  # noqa: ANN401 - optional native Solution
    expected: NDArray[np.float64],
) -> float | None:
    """Check explicit augmented tangent states without inventing absent tangents.

    Returns:
        Finite maximum error, or None for absent/nonfinite tangent states.
    """
    if name != "augmented-adaptive":
        return None
    values = np.asarray([result.ys[key][-1] for key in ("sx", "sy")])
    return (
        float(np.max(np.abs(values - expected)))
        if np.all(np.isfinite(values))
        else None
    )


def qualification(directory: Path) -> None:  # noqa: PLR0915 - explicit retained phases
    """Record adverse primal control and independently checked sensitivity cases.

    Args:
        directory: New artifact directory; existing output is never overwritten.

    Raises:
        RuntimeError: CPU or independent numerical qualification fails.
    """
    import diffrax as d  # noqa: PLC0415 - optional native recipe
    import jax  # noqa: PLC0415 - optional native recipe
    import jax.numpy as jnp  # noqa: PLC0415 - optional native recipe

    directory.mkdir(parents=True, exist_ok=False)
    if any(device.platform != "cpu" for device in jax.devices()):
        message = "This qualification is CPU-only"
        raise RuntimeError(message)
    names = [
        "primal-adaptive",
        "augmented-adaptive",
        "frozen-17",
        "frozen-65",
        "frozen-129",
    ]
    _write(
        directory / "plan.json",
        {
            "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "versions": {
                name: version(name)
                for name in (
                    "op-engine",
                    "op-system",
                    "diffrax",
                    "jax",
                    "jaxlib",
                    "numpy",
                    "scipy",
                )
            },
            "planned": names,
            "model": "x'=a*x-x*y; y'=-a*y+x*y; initial=(1,1), a=1",
            "times": [0, 10],
            "dt0": 10,
            "rtol": 1e-9,
            "atol": 1e-12,
            "max_steps": 512,
            "scope": (
                "Adverse primal-only control; caller-augmented sensitivities "
                "and frozen-grid refinement. No general sensitivity guarantee."
            ),
            "timing": (
                "No performance comparison; use the existing isolated "
                "benchmark worker for separate value/gradient costs."
            ),
        },
    )
    expected = np.asarray([np.sin(10) + 1 - np.cos(10), 1 - np.cos(10) - np.sin(10)])

    _independent_reference(directory, expected)
    rows = []
    for name in names:
        _write(directory / "active-phase.json", {"case": name})
        solve, function = _functions(name)
        try:
            result = solve(jnp.asarray(1.0), d.RecursiveCheckpointAdjoint())
            np.savez(
                directory / f"{name}-solution.npz",
                **{key: np.asarray(value) for key, value in result.ys.items()},
            )
            native = {
                "result": str(result.result),
                "successful": bool(result.result == d.RESULTS.successful),
                "stats": {key: int(value) for key, value in result.stats.items()},
            }
            _write(directory / f"{name}-native.json", native)
            state_error = _state_error(result)
            native["sensitivity_state_error"] = _sensitivity_state_error(
                name, result, expected
            )
            _write(directory / f"{name}-native.json", native)
            if not native["successful"] or state_error is None:
                rows.append({
                    "case": name,
                    **native,
                    "state_error": state_error,
                    "sensitivity_absolute_error": None,
                    "AD_modes_agree": None,
                    "control_passed": False,
                    "role": "unresolved-native-solve",
                    "reason": (
                        "Native solve refused or returned nonfinite nominal "
                        "states; raw outputs retained"
                    ),
                })
                _write(directory / "rows.json", rows)
                continue
            forward, forward_aux = jax.jit(
                jax.jacfwd(function(d.ForwardMode()), has_aux=True)
            )(jnp.asarray(1.0))
            np.save(directory / f"{name}-forward.npy", np.asarray(forward))
            native["forward_result"] = str(forward_aux[0])
            native["forward_stats"] = {
                key: int(value) for key, value in forward_aux[1].items()
            }
            _write(directory / f"{name}-native.json", native)
            reverse, reverse_aux = jax.jit(
                jax.jacrev(function(d.RecursiveCheckpointAdjoint()), has_aux=True)
            )(jnp.asarray(1.0))
            np.save(directory / f"{name}-reverse.npy", np.asarray(reverse))
            native["forward_result"] = str(forward_aux[0])
            native["reverse_result"] = str(reverse_aux[0])
            native["forward_stats"] = {
                key: int(value) for key, value in forward_aux[1].items()
            }
            native["reverse_stats"] = {
                key: int(value) for key, value in reverse_aux[1].items()
            }
            native["derivative_paths_successful"] = bool(
                forward_aux[0] == d.RESULTS.successful
                and reverse_aux[0] == d.RESULTS.successful
            )
            _write(directory / f"{name}-native.json", native)
            error = float(np.max(np.abs(np.asarray(reverse) - expected)))
            agrees = bool(np.allclose(forward, reverse, rtol=1e-11, atol=1e-11))
            passed = (
                native["successful"]
                and native["derivative_paths_successful"]
                and agrees
                and state_error < 1e-12
                and np.isfinite(error)
            )
            if name == "primal-adaptive":
                passed = passed and error > 100
            if name in {"augmented-adaptive", "frozen-129"}:
                passed = passed and error < 2e-7
            if name == "augmented-adaptive":
                passed = (
                    passed
                    and native["sensitivity_state_error"] is not None
                    and native["sensitivity_state_error"] < 2e-7
                )
            rows.append({
                "case": name,
                **native,
                "state_error": state_error,
                "sensitivity_absolute_error": error if np.isfinite(error) else None,
                "AD_modes_agree": agrees,
                "control_passed": bool(passed),
                "role": (
                    "adverse-primal-control"
                    if name == "primal-adaptive"
                    else "augmented-sensitivity-control"
                    if name == "augmented-adaptive"
                    else "frozen-map-refinement"
                ),
            })
            _write(directory / "rows.json", rows)
        except Exception as error:
            _write(
                directory / "fault.json",
                {"case": name, "type": type(error).__name__, "message": str(error)},
            )
            raise
    passed = len(rows) == len(names) and all(row["control_passed"] for row in rows)
    _write(
        directory / "qualification.json",
        {"planned": len(names), "recorded": len(rows), "passed": passed},
    )
    if not passed:
        message = "Equilibrium qualification failed; raw adverse outputs retained"
        raise RuntimeError(message)


if __name__ == "__main__":
    import jax

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, required=True)
    arguments = parser.parse_args()
    enable = getattr(jax, "enable_x64", None)
    if enable is None:
        enable = jax.experimental.enable_x64
    with enable():
        qualification(arguments.directory)
