# /// script
# requires-python = ">=3.12,<3.13"
# dependencies = [
#   "op-engine==0.10.0", "op-system==0.11.0",
#   "jax==0.12.1", "numpy==2.5.4", "scipy==1.18.1",
# ]
# ///
"""Qualify published core wheels with analytic inference controls on CPU float64.

Run with ``uv run --script scripts/qualify_released_stack.py``. This deliberately
installs published packages instead of the source checkout. A failed assertion
or numerical check prevents a successful receipt.
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import replace
from importlib.metadata import distributions, version
from pathlib import Path
from typing import Any, cast

import jax
import jax.numpy as jnp
import numpy as np
import op_system
from op_system import StructuralModelIdentity, compile_spec, reaction_balances
from scipy.integrate import solve_ivp

import op_engine
from op_engine import (
    Array,
    CoreSolver,
    ModelCore,
    array_namespace,
    observation_from_compiled,
    observe_model,
)
from op_engine.core_solver import AdaptiveConfig, AdaptiveStepSchedule, RunConfig

_TIMES = np.asarray([0.0, 0.2, 0.7, 1.0])
_DATA = np.asarray([0.02, 0.09, 0.31, 0.4])
_MODEL = compile_spec({
    "state": ["a", "b"],
    "kind": "transitions",
    "transitions": [{"name": "conversion", "from": "a", "to": "b", "rate": "k"}],
    "observables": {"converted": {"expr": "b"}, "total": {"expr": "a+b"}},
})
_IDENTITY = StructuralModelIdentity.from_compiled(_MODEL).digest


def _core(initial: Array) -> ModelCore:
    core = ModelCore(2, 1, _TIMES)
    core.set_initial_state(initial)
    return core


def _solve(
    rate: object,
    initial: Array,
    config: RunConfig,
    schedule: AdaptiveStepSchedule | None = None,
) -> tuple[ModelCore, CoreSolver]:
    core = _core(initial)
    xp = array_namespace(initial)

    def rhs(time: object, state: Array) -> Array:
        values = _MODEL.eval_fn(time, xp.reshape(state, (-1,)), k=rate)
        return cast("Array", xp.reshape(values, state.shape))

    solver = CoreSolver(core)
    if schedule is None:
        solver.run(rhs, config=config)
    else:
        solver.replay_adaptive_schedule(rhs, schedule, config=config)
    return core, solver


def _reference(rate: float) -> np.ndarray:
    decay = np.exp(-rate * _TIMES)
    return np.stack((decay, 1.0 - decay), axis=1)[..., None]


def _error(core: ModelCore, rate: float) -> float:
    values = np.asarray(core.state_array)
    expected = _reference(rate)
    np.testing.assert_allclose(values.sum(axis=1), 1.0, atol=2e-14, rtol=0)
    return float(np.max(abs(values - expected)))


def _observed(core: ModelCore) -> Any:  # noqa: ANN401
    return observe_model(
        core,
        [observation_from_compiled(value) for value in _MODEL.observables.values()],
    )


def _objective(rate: Array, schedule: AdaptiveStepSchedule, config: RunConfig) -> Array:
    core, _ = _solve(rate, jnp.asarray([[1.0], [0.0]]), config, schedule)
    values = _observed(core).series["converted"].values
    return cast("Array", jnp.sum((values - jnp.asarray(_DATA)) ** 2) / 0.04)


def _qualify_regime(rate: float) -> dict[str, object]:  # noqa: PLR0914
    initial = np.asarray([[1.0], [0.0]])
    errors = []
    for step in (0.1, 0.05):
        core, _ = _solve(rate, initial, RunConfig(method="rk4", fixed_max_step=step))
        errors.append(_error(core, rate))
    if not errors[1] < errors[0] / 10:
        msg = "RK4 refinement did not reduce analytic trajectory error"
        raise AssertionError(msg)
    np.testing.assert_allclose(
        np.asarray(core.state_array), _reference(rate), atol=3e-6, rtol=0
    )
    references = solve_ivp(
        lambda _t, y: [-rate * y[0], rate * y[0]],
        (0, 1),
        [1.0, 0.0],
        t_eval=_TIMES,
        method="DOP853",
        rtol=1e-12,
        atol=1e-14,
    )
    if not references.success:
        raise AssertionError(references.message)
    np.testing.assert_allclose(
        references.y.T[..., None], _reference(rate), atol=1e-11, rtol=0
    )
    config = RunConfig(
        method="dopri5",
        adaptive=True,
        adaptive_cfg=AdaptiveConfig(rtol=1e-8, atol=1e-11, dt_init=0.2),
        replay_model_id=_IDENTITY,
        replay_require_provenance=True,
    )
    adaptive, solver = _solve(rate, initial, config)
    schedule = solver.last_adaptive_schedule
    if schedule is None:
        msg = "Adaptive discovery produced no replay schedule"
        raise AssertionError(msg)
    adaptive_error = _error(adaptive, rate)
    np.testing.assert_allclose(
        np.asarray(adaptive.state_array), _reference(rate), atol=2e-8, rtol=0
    )
    loose, _ = _solve(
        rate,
        initial,
        replace(config, adaptive_cfg=AdaptiveConfig(rtol=1e-3, atol=1e-6, dt_init=0.2)),
    )
    if adaptive_error > _error(loose, rate) + 1e-13:
        msg = "Tighter adaptive tolerances increased analytic error"
        raise AssertionError(msg)
    replay, _ = _solve(rate, initial, config, schedule)
    np.testing.assert_allclose(
        replay.state_array, adaptive.state_array, rtol=1e-12, atol=1e-14
    )
    observed = _observed(replay)
    np.testing.assert_allclose(observed.series["total"].values, 1, atol=2e-14, rtol=0)
    np.testing.assert_allclose(
        observed.series["converted"].values,
        _reference(rate)[:, 1, 0],
        atol=2e-8,
        rtol=0,
    )
    residual = 1 - np.exp(-rate * _TIMES) - _DATA
    expected_value = np.sum(residual**2) / 0.04
    expected_gradient = np.sum(2 * residual * _TIMES * np.exp(-rate * _TIMES)) / 0.04
    value, gradient = jax.jit(
        jax.value_and_grad(lambda k: _objective(k, schedule, config))
    )(jnp.asarray(rate))
    np.testing.assert_allclose(value, expected_value, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(gradient, expected_gradient, rtol=2e-5, atol=2e-6)
    # This differentiates the discrete solve on this frozen schedule, not discovery.
    bad = CoreSolver(_core(initial))
    try:
        bad.replay_adaptive_schedule(
            lambda _t, state: state,
            schedule,
            config=replace(config, replay_model_id="incompatible-model"),
        )
    except ValueError as error:
        diagnostic = str(error)
        if "model_id mismatch" not in diagnostic:
            raise
    else:
        msg = "Incompatible replay unexpectedly advanced"
        raise AssertionError(msg)
    np.testing.assert_array_equal(bad.core.get_current_state(), initial)
    if bad.core.current_step != 0:
        msg = "Rejected replay changed the state"
        raise AssertionError(msg)
    return {
        "rate": rate,
        "fixed_steps": [0.1, 0.05],
        "fixed_errors": errors,
        "adaptive_rtol": 1e-8,
        "adaptive_atol": 1e-11,
        "adaptive_error": adaptive_error,
        "loose_error": _error(loose, rate),
        "objective": float(value),
        "gradient": float(gradient),
        "gradient_reference": float(expected_gradient),
        "replay_refusal": diagnostic,
    }


def main(*, release_pair: tuple[str, str] = ("0.10.0", "0.11.0")) -> None:
    """Emit a receipt only when every independently specified check passes.

    Raises:
        RuntimeError: The imported distributions are not the isolated release pair.
        AssertionError: An analytic or numerical qualification check fails.
    """
    for name, expected in zip(("op-engine", "op-system"), release_pair, strict=True):
        if version(name) != expected:
            msg = f"Expected published {name}=={expected}"
            raise RuntimeError(msg)
    package_paths = {
        "op_engine": str(Path(op_engine.__file__).resolve()),
        "op_system": str(Path(op_system.__file__).resolve()),
    }
    checkout = Path(__file__).resolve().parents[1]
    if any(Path(path).is_relative_to(checkout) for path in package_paths.values()):
        msg = "Qualification must import installed wheels outside the checkout"
        raise RuntimeError(msg)
    report = reaction_balances(_MODEL)
    if not report.fully_covered or tuple(law.coefficients for law in report.laws) != (
        (1, 1),
    ):
        msg = "Expected the independently known closed transfer balance"
        raise AssertionError(msg)
    jax.config.update("jax_platform_name", "cpu")
    with jax.enable_x64():
        results = []
        for rate in (0.15, 1.2, 3.0):
            print(f"Qualifying released stack at k={rate}", file=sys.stderr, flush=True)
            results.append(_qualify_regime(rate))
    print(
        json.dumps(
            {
                "python": platform.python_version(),
                "dtype": "float64",
                "device": "CPU",
                "model_identity": _IDENTITY,
                "package_paths": package_paths,
                "times": _TIMES.tolist(),
                "data": _DATA.tolist(),
                "balance_coefficients": report.laws[0].coefficients,
                "versions": {d.metadata["Name"]: d.version for d in distributions()},
                "scope": (
                    "synthetic transfer; static output grid; "
                    "frozen-mesh first derivative"
                ),
                "regimes": results,
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
