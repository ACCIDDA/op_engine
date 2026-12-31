"""Step-size control across output intervals and non-finite failures."""

from __future__ import annotations

import operator
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from op_engine import (
    CoreSolver,
    DenseNewtonSolver,
    ModelCore,
    NewtonConfig,
    NonlinearMethodConfig,
)
from op_engine.core_solver import (
    AdaptiveConfig,
    AdaptiveStepSchedule,
    DtControllerConfig,
    NonFiniteStepError,
    RunConfig,
    initial_step_size,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

ADAPTIVE_METHODS = (
    "euler",
    "heun",
    "rk4",
    "dopri5",
    "implicit-euler",
    "trapezoidal",
    "ros2",
    "sdirk2",
)
TIGHT = AdaptiveConfig(rtol=1e-6, atol=1e-9)


@pytest.fixture(params=["numpy", "jax", "torch"])
def xp(request: pytest.FixtureRequest) -> Iterator[Any]:
    """Yield each eager CPU float64 namespace.

    Yields:
        NumPy, ``jax.numpy`` with x64 enabled, or Torch.
    """
    if request.param == "jax":
        jax = pytest.importorskip("jax")
        previous = jax.config.jax_enable_x64
        jax.config.update("jax_enable_x64", True)  # noqa: FBT003
        yield jax.numpy
        jax.config.update("jax_enable_x64", previous)
    else:
        yield pytest.importorskip(request.param)


def _solve(  # noqa: PLR0913
    xp: Any,  # noqa: ANN401
    method: str,
    rhs: Callable[[float, Any], Any],
    initial: float,
    times: Any,  # noqa: ANN401
    *,
    slope: Callable[[Any], Any],
    adaptive: AdaptiveConfig = TIGHT,
    **options: Any,  # noqa: ANN401
) -> CoreSolver:
    """Run one scalar adaptive problem.

    Returns:
        The solver after its run.
    """
    core = ModelCore(1, 1, np.asarray(times, dtype=float))
    core.set_initial_state(xp.asarray([[initial]], dtype=xp.float64))

    def jacobian(_time: float, state: Any) -> Any:  # noqa: ANN401
        return xp.reshape(slope(state), (1, 1))

    solver = CoreSolver(core)
    solver.run(
        rhs,
        config=RunConfig(
            method=cast("Any", method),
            adaptive=True,
            adaptive_cfg=adaptive,
            jacobian=jacobian,
            nonlinear=NonlinearMethodConfig(
                rhs_jacobian=jacobian,
                solver=DenseNewtonSolver(NewtonConfig(rtol=1e-10, atol=1e-12)),
            )
            if method == "sdirk2"
            else None,
            **options,
        ),
    )
    return solver


def _schedule(solver: CoreSolver) -> AdaptiveStepSchedule:
    schedule = solver.last_adaptive_schedule
    assert schedule is not None
    return schedule


def _final(solver: CoreSolver) -> float:
    return float(solver.core.get_current_state()[0, 0])


@pytest.mark.parametrize("method", ADAPTIVE_METHODS)
def test_step_size_carries_across_output_times(xp: Any, method: str) -> None:  # noqa: ANN401
    """Extra output times cost no rejections on a smooth problem.

    ``y' = -30 y`` needs steps far below the output spacing of 0.1. Restarting
    from the whole interval would reject attempts in every interval.
    """
    config = AdaptiveConfig(rtol=1e-4, atol=1e-7)
    solver = _solve(
        xp,
        method,
        lambda _t, y: -30.0 * y,
        1.0,
        np.linspace(0.0, 0.5, 6),
        slope=lambda y: -30.0 * xp.ones_like(y),
        adaptive=config,
    )
    schedule = _schedule(solver)
    assert schedule.rejected_attempts is not None
    assert sum(schedule.rejected_attempts[1:]) == 0
    assert min(len(steps) for steps in schedule.step_sizes[:2]) > 1
    # Each interval still ends exactly on its output time.
    for steps in schedule.step_sizes:
        assert sum(steps) == pytest.approx(0.1, rel=1e-12)
    assert _final(solver) == pytest.approx(np.exp(-15.0), abs=1e-3)


def test_clamped_step_does_not_shorten_the_next_one(xp: Any) -> None:  # noqa: ANN401
    """A tiny output interval leaves the earlier proposal in place.

    On ``y' = 2t`` with ``rtol=0`` and ``atol=1e-2`` the Euler error norm is
    ``50 h**2``, so the preferred step is ``0.9 / sqrt(50) = 0.127`` everywhere.
    ``fac_max`` alone would allow only 0.005 after the interval of 0.001.
    """
    config = AdaptiveConfig(rtol=0.0, atol=1e-2, dt_init=0.1)
    solver = _solve(
        xp,
        "euler",
        lambda t, y: 2.0 * t + 0.0 * y,
        0.0,
        [0.0, 1.0, 1.001, 2.001],
        slope=lambda y: 0.0 * y,
        adaptive=config,
    )
    schedule = _schedule(solver)
    assert schedule.step_sizes[1] == pytest.approx((0.001,))
    assert schedule.step_sizes[2][0] == pytest.approx(0.9 / np.sqrt(50.0), rel=1e-6)
    assert schedule.rejected_attempts == (0, 0, 0)


@pytest.mark.parametrize("method", ["heun", "dopri5", "implicit-euler", "sdirk2"])
def test_coarse_first_interval_tightens_with_tolerance(xp: Any, method: str) -> None:  # noqa: ANN401
    """Tolerance, not the output grid, sets the first accepted step."""
    first = [
        _schedule(
            _solve(
                xp,
                method,
                lambda _t, y: -y,
                1.0,
                [0.0, 1.0],
                slope=lambda y: -xp.ones_like(y),
                adaptive=AdaptiveConfig(rtol=rtol, atol=rtol * 1e-3),
            )
        ).step_sizes[0][0]
        for rtol in (1e-2, 1e-4, 1e-6)
    ]
    assert 1.0 > first[0] > first[1] > first[2]


def test_dt_init_applies_once_and_is_respected(xp: Any) -> None:  # noqa: ANN401
    """An explicit first step starts the run; later intervals continue from it."""
    seen: list[float] = []

    def rhs(time: float, y: Any) -> Any:  # noqa: ANN401
        seen.append(time)
        return -y

    config = AdaptiveConfig(rtol=1e-6, atol=1e-9, dt_init=1e-3)
    solver = _solve(
        xp, "dopri5", rhs, 1.0, [0.0, 1.0, 2.0], slope=operator.neg, adaptive=config
    )
    steps = _schedule(solver).step_sizes
    assert steps[0][0] == 1e-3
    assert steps[1][0] > 1e-2
    # No starting-step probe: every early stage lies in the first step.
    assert max(seen[:6]) <= 1e-3


def test_starting_step_reuses_the_initial_derivative() -> None:
    """The estimate adds one evaluation; the first step reuses the other."""
    times: list[float] = []

    def rhs(time: float, y: Any) -> Any:  # noqa: ANN401
        times.append(float(time))
        return -y

    _solve(np, "dopri5", rhs, 1.0, [0.0, 1.0], slope=operator.neg)
    assert times.count(0.0) == 1


def test_starting_probe_stays_before_a_forcing_jump() -> None:
    """The probe never crosses a declared discontinuity."""
    seen: list[float] = []

    def rhs(time: float, y: Any) -> Any:  # noqa: ANN401
        seen.append(float(time))
        return 0.0 * y + (0.0 if time < 1e-9 else 1.0)

    solver = _solve(
        np,
        "dopri5",
        rhs,
        0.0,
        [0.0, 1.0],
        slope=lambda y: 0.0 * y,
        forcing_breakpoints=(1e-9,),
    )
    assert seen[1] <= 1e-9
    assert _final(solver) == pytest.approx(1.0 - 1e-9, rel=1e-12)


def test_initial_step_size_matches_the_published_algorithm(xp: Any) -> None:  # noqa: ANN401
    """Compare with a direct evaluation of HNW II.4 for ``y' = -2 y``.

    With ``rtol=0`` and ``atol=1``, ``d0=1``, ``d1=2`` and ``h0=0.005``. The
    Euler probe changes the derivative by ``4 h0``, so ``d2=4`` and
    ``h1 = (0.01 / 4) ** (1 / 5)``, which ``100 h0 = 0.5`` does not limit.
    """
    state = xp.asarray([1.0, 1.0], dtype=xp.float64)
    result = initial_step_size(
        lambda _t, y: cast("Any", -2.0 * cast("Any", y)),
        0.0,
        state,
        order=4,
        max_step=10.0,
        rtol=0.0,
        atol=1.0,
    )
    assert result.dtype == state.dtype
    assert float(cast("Any", result)) == pytest.approx(0.0025**0.2, rel=1e-12)


def test_initial_step_size_stays_within_its_limit(xp: Any) -> None:  # noqa: ANN401
    """Flat and non-finite derivatives both give a usable positive step."""
    state = xp.asarray([0.0], dtype=xp.float64)
    for factor in (0.0, float("inf"), float("nan")):
        value = float(
            cast(
                "Any",
                initial_step_size(
                    lambda _t, y, c=factor: cast("Any", y) * 0.0 + c,
                    0.0,
                    state,
                    order=4,
                    max_step=0.25,
                    rtol=1e-3,
                    atol=1e-6,
                ),
            )
        )
        assert 0.0 < value <= 0.25


@pytest.mark.parametrize("method", ["dopri5", "heun", "implicit-euler", "ros2"])
@pytest.mark.filterwarnings("ignore:overflow encountered:RuntimeWarning")
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_unrecoverable_overflow_names_time_step_and_component(
    xp: Any,  # noqa: ANN401
    method: str,
) -> None:
    """A right-hand side undefined past ``t=1`` cannot be crossed."""

    def rhs(time: float, y: Any) -> Any:  # noqa: ANN401
        return y * (float("nan") if time > 1.0 else -1.0)

    with pytest.raises(NonFiniteStepError, match="component") as caught:
        _solve(
            xp,
            method,
            rhs,
            1.0,
            [0.0, 2.0],
            slope=lambda y: -xp.ones_like(y),
            adaptive=AdaptiveConfig(rtol=1e-3, atol=1e-6),
        )
    error = caught.value
    assert error.time == pytest.approx(1.0, abs=1e-4)
    assert 0.0 < error.step_size < 1e-6
    assert error.components == (0,)
    assert isinstance(error, RuntimeError)


def test_overflow_that_a_shorter_step_avoids_is_recovered(xp: Any) -> None:  # noqa: ANN401
    """Non-finite attempts are rejected while a shorter step can succeed."""

    def rhs(_time: float, y: Any) -> Any:  # noqa: ANN401
        return -(xp.where(y < 0.0, float("nan"), y))

    solver = _solve(
        xp,
        "heun",
        rhs,
        1.0,
        [0.0, 5.0],
        slope=operator.neg,
        adaptive=AdaptiveConfig(rtol=1e-3, atol=1e-6, dt_init=5.0),
    )
    rejected = _schedule(solver).rejected_attempts
    assert rejected is not None
    assert rejected[0] >= 1
    assert _final(solver) == pytest.approx(np.exp(-5.0), rel=1e-2)


@pytest.mark.parametrize("dt_init", [None, 0.5])
def test_non_finite_start_fails_without_shrinking(
    xp: Any,  # noqa: ANN401
    dt_init: float | None,
) -> None:
    """No step can repair a derivative that is non-finite at the start."""
    calls: list[float] = []

    def rhs(time: float, y: Any) -> Any:  # noqa: ANN401
        calls.append(time)
        return y * float("nan")

    with pytest.raises(NonFiniteStepError) as caught:
        _solve(
            xp,
            "dopri5",
            rhs,
            1.0,
            [0.0, 1.0],
            slope=lambda y: y,
            adaptive=AdaptiveConfig(dt_init=dt_init),
        )
    assert caught.value.time == 0.0
    assert len(calls) <= 8


def test_finite_exhaustion_keeps_its_own_errors() -> None:
    """Tolerance failures are not reported as non-finite steps."""

    def ramp(time: float, y: Any) -> Any:  # noqa: ANN401
        return 2.0 * time + 0.0 * y

    strict = AdaptiveConfig(rtol=0.0, atol=1e-12, dt_init=1.0, max_reject=2)
    with pytest.raises(RuntimeError, match="rejected") as rejected:
        _solve(np, "euler", ramp, 0.0, [0.0, 1.0], slope=lambda y: y, adaptive=strict)
    assert not isinstance(rejected.value, NonFiniteStepError)
    with pytest.raises(RuntimeError) as underflow:
        _solve(
            np,
            "euler",
            ramp,
            0.0,
            [0.0, 1.0],
            slope=lambda y: y,
            adaptive=AdaptiveConfig(rtol=0.0, atol=1e-12, dt_init=1.0),
            dt_controller=DtControllerConfig(dt_min=0.5),
        )
    assert not isinstance(underflow.value, NonFiniteStepError)
