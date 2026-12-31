"""Step-size control across output intervals and non-finite failures."""

from __future__ import annotations

import itertools
import operator
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from op_engine import (
    Array,
    CoreSolver,
    DenseNewtonSolver,
    ModelCore,
    NewtonConfig,
    NewtonKrylovSolver,
    NonlinearMethodConfig,
    NonlinearProblem,
    NonlinearSolveResult,
)
from op_engine.core_solver import (
    AdaptiveConfig,
    AdaptiveStepSchedule,
    DtControllerConfig,
    NonFiniteStepError,
    OperatorSpecs,
    RunConfig,
    _StepController,  # noqa: PLC2701
    initial_step_size,
)
from op_engine.impulses import StateImpulse
from op_engine.matrix_ops import make_stage_operator_factory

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


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("euler", (2, 2)),
        ("heun", (2, 2)),
        ("rk4", (11, 11)),
        ("dopri5", (7, 6)),
        ("implicit-euler", (3, 3)),
        ("sdirk2", (60, 60)),
    ],
)
def test_rhs_work_counts_actual_eager_calls(
    xp: Any,  # noqa: ANN401
    method: str,
    expected: tuple[int, int],
) -> None:
    """Constant drift exposes FSAL, doubling and all six nonlinear stages."""
    calls: list[float] = []

    def rhs(time: float, state: Any) -> Any:  # noqa: ANN401
        calls.append(time)
        return xp.ones_like(state)

    solver = _solve(
        xp,
        method,
        rhs,
        0.0,
        [0.0, 0.25, 0.5],
        slope=xp.zeros_like,
        adaptive=AdaptiveConfig(rtol=0, atol=1e-8, dt_init=0.25),
        dt_controller=DtControllerConfig(dt_max=0.25),
    )
    schedule = _schedule(solver)
    assert schedule.step_sizes == ((0.25,), (0.25,))
    assert schedule.rejected_attempts == (0, 0)
    assert schedule.rhs_evaluations == expected
    assert len(calls) == sum(expected)
    # SDIRK performs six stages per doubled attempt, each with one initial
    # residual, eight unrolled Newton updates and one final RHS: 6*(1+8+1).
    assert _final(solver) == pytest.approx(0.5)


def test_rhs_startup_probes_belong_to_first_interval(xp: Any) -> None:  # noqa: ANN401
    """Both automatic-start probes are retained even when the first is reused."""
    calls: list[float] = []

    def rhs(time: float, state: Any) -> Any:  # noqa: ANN401
        calls.append(time)
        return xp.ones_like(state)

    solver = _solve(
        xp,
        "dopri5",
        rhs,
        0.0,
        [0.0, 0.125, 0.25],
        slope=xp.zeros_like,
        adaptive=AdaptiveConfig(rtol=0, atol=1e-8),
    )
    schedule = _schedule(solver)
    expected = (2 + 6 * len(schedule.step_sizes[0]), 6 * len(schedule.step_sizes[1]))
    assert schedule.rhs_evaluations == expected
    assert len(calls) == sum(expected)


@pytest.mark.parametrize("method", ["euler", "heun", "rk4", "dopri5"])
def test_rhs_work_includes_rejected_attempts(xp: Any, method: str) -> None:  # noqa: ANN401
    """Rejected restarts reuse stage zero; only DOPRI also reuses accepted FSAL."""
    calls: list[float] = []

    def rhs(time: float, state: Any) -> Any:  # noqa: ANN401
        calls.append(time)
        return -10.0 * state

    solver = _solve(
        xp,
        method,
        rhs,
        1.0,
        [0.0, 0.25],
        slope=lambda state: -10.0 * xp.ones_like(state),
        adaptive=AdaptiveConfig(rtol=0, atol=1e-5, dt_init=0.25),
    )
    schedule = _schedule(solver)
    assert schedule.rejected_attempts is not None
    accepted, rejected = len(schedule.step_sizes[0]), schedule.rejected_attempts[0]
    assert rejected > 0
    if method == "dopri5":
        expected = 1 + 6 * (accepted + rejected)
    else:
        fresh, retry = {"euler": (2, 1), "heun": (2, 1), "rk4": (11, 10)}[method]
        expected = fresh * accepted + retry * rejected
    assert schedule.rhs_evaluations == (expected,)
    assert len(calls) == expected


def test_rhs_work_forcing_and_impulses_stays_in_output_interval(xp: Any) -> None:  # noqa: ANN401
    """Segment boundaries invalidate FSAL without creating extra output rows."""
    calls: list[float] = []

    def rhs(time: float, state: Any) -> Any:  # noqa: ANN401
        calls.append(time)
        return xp.ones_like(state) * (1.0 if time < 0.125 else 2.0)

    solver = _solve(
        xp,
        "dopri5",
        rhs,
        0.0,
        [0.0, 0.25],
        slope=xp.zeros_like,
        adaptive=AdaptiveConfig(rtol=0, atol=1e-8, dt_init=0.125),
        dt_controller=DtControllerConfig(dt_max=0.125),
        forcing_breakpoints=(0.125,),
        impulses=(StateImpulse(0.125, lambda _time, state: state + 1.0, name="dose"),),
        replay_model_id="constant-drift-map",
    )
    schedule = _schedule(solver)
    assert schedule.rhs_evaluations == (14,)
    assert len(calls) == 14
    assert _final(solver) == pytest.approx(1.375)


def test_rhs_work_excludes_supplied_jvp_calls() -> None:
    """Checked Newton-Krylov derivative actions are separate from RHS work."""
    rhs_calls: list[float] = []
    jvp_calls: list[float] = []

    def rhs(time: float, state: Array) -> Array:
        rhs_calls.append(time)
        return np.ones_like(state)

    def jvp(time: float, _state: Array, vector: Array) -> Array:
        jvp_calls.append(time)
        return np.zeros_like(vector)

    core = ModelCore(1, 1, np.array([0.0, 0.25]))
    core.set_initial_state(np.zeros((1, 1)))
    solver = CoreSolver(core)
    solver.run(
        rhs,
        config=RunConfig(
            method="sdirk2",
            adaptive=True,
            adaptive_cfg=AdaptiveConfig(rtol=0, atol=1e-8, dt_init=0.25),
            nonlinear=NonlinearMethodConfig(rhs_jvp=jvp, solver=NewtonKrylovSolver()),
        ),
    )
    assert _schedule(solver).rhs_evaluations == (18,)
    assert len(rhs_calls) == 18
    assert len(jvp_calls) > 0


def test_rhs_work_remains_unrecorded_for_opaque_nonlinear_solver() -> None:
    """Arbitrary native solvers may execute residuals inside compiled loops."""

    class OpaqueSolver:
        """Delegate without claiming a transparent residual execution contract."""

        @staticmethod
        def solve(problem: NonlinearProblem, guess: Array, /) -> NonlinearSolveResult:
            """Return the native solver result without exposing its execution."""
            return DenseNewtonSolver().solve(problem, guess)

    core = ModelCore(1, 1, np.array([0.0, 0.25]))
    core.set_initial_state(np.zeros((1, 1)))
    solver = CoreSolver(core)
    solver.run(
        lambda _t, state: np.ones_like(state),
        config=RunConfig(
            method="sdirk2",
            adaptive=True,
            adaptive_cfg=AdaptiveConfig(rtol=0, atol=1e-8, dt_init=0.25),
            nonlinear=NonlinearMethodConfig(
                rhs_jacobian=lambda _t, _state: np.zeros((1, 1)),
                solver=OpaqueSolver(),
            ),
        ),
    )
    assert _schedule(solver).rhs_evaluations is None
    assert _final(solver) == pytest.approx(0.25)


def test_rhs_work_single_output_has_no_calls() -> None:
    """A zero-interval recording distinguishes known zero from unrecorded."""
    core = ModelCore(1, 1, np.array([0.0]))
    core.set_initial_state(np.zeros((1, 1)))
    solver = CoreSolver(core)

    def unexpected(_time: float, _state: Array) -> Array:
        msg = "No RHS evaluation is needed without an interval"
        raise AssertionError(msg)

    solver.run(unexpected, config=RunConfig(method="dopri5", adaptive=True))
    assert _schedule(solver).rhs_evaluations == ()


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


@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("offset", [0.0, 738_000.0])
@pytest.mark.parametrize("method", ["dopri5", "rk4"])
def test_finite_time_blow_up_reports_its_actual_limit(
    method: str, offset: float
) -> None:
    """Finite singular approaches stop at clock resolution or a nonfinite step."""
    with pytest.raises(
        RuntimeError, match=r"non-finite|floating-point time coordinate"
    ):
        _solve(
            np,
            method,
            lambda _t, y: y * y,
            1.0,
            [offset, offset + 2.0],
            slope=lambda y: y * y,
            adaptive=AdaptiveConfig(rtol=1e-4, atol=1e-7),
        )


def test_retries_are_strictly_shorter_than_rejected_steps() -> None:
    """Rounding to a coarse clock never restores a rejected step."""
    generator = np.random.default_rng(355)
    offset = 738_000.0
    unit = float(np.spacing(offset))
    for _ in range(500):
        control = _StepController(
            AdaptiveConfig(max_reject=100),
            DtControllerConfig(),
            proposal=unit * float(generator.uniform(1.0, 6.0)),
        )
        sizes = [control.next_size(offset, 1.0)]
        assert sizes[0] <= control.proposal
        while sizes[-1] > unit:
            control.reject(offset, 1.2, 5)
            sizes.append(control.next_size(offset, 1.0))
        assert all(b < a for a, b in itertools.pairwise(sizes))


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


def test_torch_gradient_run_passes_host_times() -> None:
    """Time lookups on the host work, as they do in ordinary explicit steps."""
    torch = pytest.importorskip("torch")
    rate = torch.tensor(1.0, dtype=torch.float64, requires_grad=True)
    times = np.asarray([0.0, 1.0, 2.0])
    core = ModelCore(1, 1, times)
    core.set_initial_state(rate * torch.ones((1, 1), dtype=torch.float64))
    table = np.asarray([1.0, 2.0])

    def rhs(time: float, y: Any) -> Any:  # noqa: ANN401
        return -float(np.interp(time, [0.0, 2.0], table)) * rate * y

    CoreSolver(core).run(
        rhs, config=RunConfig(method="dopri5", adaptive=True, adaptive_cfg=TIGHT)
    )
    final = core.get_current_state()[0, 0]
    cast("Any", final).backward()
    # y(2) = k * exp(-3 k), so the derivative at k = 1 is -2 * exp(-3).
    assert float(final) == pytest.approx(np.exp(-3.0), rel=1e-5)
    assert float(cast("Any", rate.grad)) == pytest.approx(-2.0 * np.exp(-3.0), rel=1e-5)


@pytest.mark.parametrize("method", ["heun", "implicit-euler", "sdirk2"])
def test_steps_add_up_at_a_large_time_offset(xp: Any, method: str) -> None:  # noqa: ANN401
    """Recorded steps match the clock where its resolution is about 1e-10."""
    solver = _solve(
        xp,
        method,
        lambda _t, y: -3.0 * y,
        1.0,
        738_000.0 + np.asarray([0.0, 0.7, 1.1]),
        slope=lambda y: -3.0 * xp.ones_like(y),
        adaptive=AdaptiveConfig(rtol=1e-5, atol=1e-8),
    )
    schedule = _schedule(solver)
    for left, right, steps in zip(
        schedule.output_times[:-1],
        schedule.output_times[1:],
        schedule.step_sizes,
        strict=True,
    ):
        assert len(steps) > 10
        assert sum(steps) == right - left


@pytest.mark.parametrize("method", ["heun", "implicit-euler", "ros2", "sdirk2"])
def test_steps_land_exactly_on_output_times(xp: Any, method: str) -> None:  # noqa: ANN401
    """Rounding in ``t + (t1 - t)`` never adds a sliver step."""
    start, end = 0.13, 1.7
    assert start + (end - start) < end
    solver = _solve(
        xp,
        method,
        lambda _t, y: 0.0 * y,
        1.0,
        [start, end],
        slope=lambda y: 0.0 * y,
        adaptive=AdaptiveConfig(dt_init=5.0),
    )
    assert len(_schedule(solver).step_sizes[0]) == 1


def test_starting_step_respects_controller_limits() -> None:
    """``dt_min`` and ``dt_max`` bound the estimate and ``dt_init``."""

    def first(controller: DtControllerConfig, dt_init: float | None = None) -> float:
        solver = _solve(
            np,
            "heun",
            lambda _t, y: -y,
            1.0,
            [0.0, 1.0],
            slope=operator.neg,
            adaptive=AdaptiveConfig(rtol=1e-3, atol=1e-6, dt_init=dt_init),
            dt_controller=controller,
        )
        return _schedule(solver).step_sizes[0][0]

    free = first(DtControllerConfig())
    assert 0.001 < free < 0.01
    assert first(DtControllerConfig(dt_max=0.001)) == pytest.approx(0.001)
    assert first(DtControllerConfig(dt_max=0.001), 0.5) == pytest.approx(0.001)
    assert first(DtControllerConfig(dt_min=0.01)) == pytest.approx(0.01)


@pytest.mark.parametrize("kind", ["forcing", "impulse"])
def test_starting_probe_scales_with_the_first_segment(kind: str) -> None:
    """A flat start probes 1e-6 of the distance to the first jump."""
    seen: list[float] = []

    def rhs(time: float, y: Any) -> Any:  # noqa: ANN401
        seen.append(float(time))
        return 0.0 * y

    options: dict[str, Any] = (
        {"forcing_breakpoints": (0.1,)}
        if kind == "forcing"
        else {
            "impulses": (StateImpulse(0.1, lambda _t, state: state),),
            "replay_model_id": "flat",
        }
    )
    _solve(np, "heun", rhs, 1.0, [0.0, 1.0], slope=lambda y: 0.0 * y, **options)
    assert seen[1] == pytest.approx(1e-7, rel=1e-6)


def test_impulse_discards_the_reusable_stage() -> None:
    """Dormand--Prince re-evaluates the derivative after a state jump."""
    solver = _solve(
        np,
        "dopri5",
        lambda _t, y: -y,
        1.0,
        [0.0, 1.0, 2.0],
        slope=operator.neg,
        adaptive=AdaptiveConfig(rtol=1e-8, atol=1e-10),
        impulses=(StateImpulse(1.0, lambda _t, state: state + 10.0),),
        replay_model_id="jump",
    )
    expected = np.exp(-2.0) + 10.0 * np.exp(-1.0)
    assert _final(solver) == pytest.approx(expected, rel=1e-7)


def test_rejection_reuses_the_first_stage() -> None:
    """A shorter retry starts from the same state and derivative."""
    times: list[float] = []

    def rhs(time: float, y: Any) -> Any:  # noqa: ANN401
        times.append(float(time))
        return -y

    solver = _solve(
        np,
        "heun",
        rhs,
        1.0,
        [0.0, 1.0],
        slope=operator.neg,
        adaptive=AdaptiveConfig(rtol=1e-6, atol=1e-9, dt_init=1.0),
    )
    rejected = _schedule(solver).rejected_attempts
    assert rejected is not None
    assert rejected[0] > 0
    assert times.count(0.0) == 1


@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_sdirk_names_only_the_non_finite_start_component(xp: Any) -> None:  # noqa: ANN401
    """A non-finite state fails at once, before the solve spreads it."""
    core = ModelCore(2, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(xp.asarray([[float("nan")], [1.0]], dtype=xp.float64))
    calls = []

    def rhs(time: float, y: Any) -> Any:  # noqa: ANN401
        calls.append(time)
        return -y

    config = RunConfig(
        method="sdirk2",
        adaptive=True,
        nonlinear=NonlinearMethodConfig(
            rhs_jacobian=lambda _t, y: -xp.eye(2, dtype=y.dtype)
        ),
    )
    with pytest.raises(NonFiniteStepError) as caught:
        CoreSolver(core).run(rhs, config=config)
    assert caught.value.components == (0,)
    assert len(calls) < 100


@pytest.mark.parametrize("method", ["heun", "sdirk2"])
@pytest.mark.filterwarnings("ignore:invalid value encountered:RuntimeWarning")
def test_smallest_allowed_step_reports_non_finite_components(method: str) -> None:
    """Reaching ``dt_min`` names the components when the step is non-finite."""

    def rhs(time: float, y: Any) -> Any:  # noqa: ANN401
        return y * (float("nan") if time > 0.0 else -1.0)

    with pytest.raises(NonFiniteStepError) as caught:
        _solve(
            np,
            method,
            rhs,
            1.0,
            [0.0, 1.0],
            slope=operator.neg,
            adaptive=AdaptiveConfig(dt_init=0.5),
            dt_controller=DtControllerConfig(dt_min=0.2),
        )
    assert caught.value.components == (0,)
    assert caught.value.step_size >= 0.2


def test_sdirk_starting_step_uses_its_controller_order() -> None:
    """The estimate for SDIRK2 is the order-2 estimate."""
    solver = _solve(
        np,
        "sdirk2",
        lambda _t, y: -2.0 * y,
        1.0,
        [0.0, 10.0],
        slope=lambda y: -2.0 * np.ones_like(y),
        adaptive=AdaptiveConfig(rtol=0.0, atol=1e-3),
    )
    expected = initial_step_size(
        lambda _t, y: cast("Any", -2.0 * cast("Any", y)),
        0.0,
        cast("Any", np.asarray([[1.0]])),
        order=2,
        max_step=10.0,
        rtol=0.0,
        atol=1e-3,
    )
    assert _schedule(solver).step_sizes[0][0] == pytest.approx(
        float(cast("Any", expected)), rel=1e-12
    )


def test_zero_tolerance_scale_keeps_the_numpy_warning() -> None:
    """``0 / 0`` from ``atol=0`` and a zero component is still visible."""
    core = ModelCore(2, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[1.0], [0.0]]))
    config = RunConfig(
        method="heun", adaptive=True, adaptive_cfg=AdaptiveConfig(rtol=1e-3, atol=0.0)
    )
    with (
        pytest.warns(RuntimeWarning, match="invalid value"),
        pytest.raises(RuntimeError, match="rejected"),
    ):
        CoreSolver(core).run(lambda _t, y: cast("Any", -cast("Any", y)), config=config)


def test_rounding_to_the_clock_is_not_a_shortened_step() -> None:
    """A step rounded down by 1e-11 may still propose a shorter successor.

    On ``y' = 2 (t - t0)`` the Euler error norm is ``50 h**2``: a first step of about
    0.14 is accepted and the next should be ``0.9 / sqrt(50)``.
    """
    offset = 738_000.0
    first = next(h for h in (0.14, 0.139, 0.138) if (offset + h) - offset < h)
    solver = _solve(
        np,
        "euler",
        lambda t, y: 2.0 * (t - offset) + 0.0 * y,
        0.0,
        [offset, offset + 1.0],
        slope=lambda y: 0.0 * y,
        adaptive=AdaptiveConfig(rtol=0.0, atol=1e-2, dt_init=first),
    )
    steps = _schedule(solver).step_sizes[0]
    assert steps[0] == pytest.approx(first, abs=1e-9)
    assert steps[1] == pytest.approx(0.9 / np.sqrt(50.0), rel=1e-6)


@pytest.mark.parametrize("method", ADAPTIVE_METHODS)
@pytest.mark.parametrize("fraction", [0.25, 0.5, 0.75])
def test_unrepresentable_step_is_refused(method: str, fraction: float) -> None:
    """A solver cannot integrate a shorter duration than its clock advance.

    The exact solution changes by one across the single representable interval.
    A three-quarter-ULP proposal previously returned 0.75 at its endpoint.
    """
    start = 1.0
    end = float(np.nextafter(start, np.inf))
    with pytest.raises(RuntimeError, match="floating-point time coordinate"):
        _solve(
            np,
            method,
            lambda _t, y: np.full_like(y, 2.0**52),
            0.0,
            [start, end],
            slope=np.zeros_like,
            adaptive=AdaptiveConfig(dt_init=fraction * (end - start)),
        )


@pytest.mark.parametrize("method", ADAPTIVE_METHODS)
def test_one_clock_increment_remains_a_valid_step(method: str) -> None:
    """The exact one-ULP interval is still integrated when it fits the proposal."""
    start = 1.0
    end = float(np.nextafter(start, np.inf))
    solver = _solve(
        np,
        method,
        lambda _t, y: np.full_like(y, 2.0**52),
        0.0,
        [start, end],
        slope=np.zeros_like,
        adaptive=AdaptiveConfig(dt_init=end - start),
    )
    assert float(solver.core.state_array[-1, 0, 0]) == pytest.approx(1.0)
    assert _schedule(solver).step_sizes == ((end - start,),)


@pytest.mark.parametrize("start", [-1.0, 0.0, -float(np.nextafter(0.0, np.inf))])
def test_forward_clock_spacing_is_used(start: float) -> None:
    """Negative times and subnormal spacing retain their positive next step."""
    following = float(np.nextafter(start, np.inf))
    step = following - start
    control = _StepController(AdaptiveConfig(), DtControllerConfig(), proposal=step)
    assert control.next_size(start, 2.0 * step) == step


@pytest.mark.parametrize(
    ("method", "calls"),
    [("imex-euler", 3), ("imex-heun-tr", 6), ("imex-trbdf2", 9)],
)
def test_rhs_work_imex_counts_explicit_callback_only(
    xp: Any,  # noqa: ANN401
    method: str,
    calls: int,
) -> None:
    """Zero implicit drift gives y=t and independently counted companion solves."""
    seen: list[float] = []
    base = xp.zeros((1, 1), dtype=xp.float64)
    euler = make_stage_operator_factory(lambda _ctx: base, scheme="implicit-euler")
    trapezoidal = make_stage_operator_factory(lambda _ctx: base, scheme="trapezoidal")
    operators = (
        OperatorSpecs(tr=trapezoidal, bdf2=euler)
        if method == "imex-trbdf2"
        else OperatorSpecs(default=euler if method == "imex-euler" else trapezoidal)
    )
    core = ModelCore(1, 1, np.asarray([0.0, 0.25, 0.5]))
    core.set_initial_state(xp.zeros((1, 1), dtype=xp.float64))

    def rhs(time: float, state: Any) -> Any:  # noqa: ANN401
        seen.append(float(time))
        return xp.ones_like(state)

    solver = CoreSolver(core)
    solver.run(
        rhs,
        config=RunConfig(
            method=cast("Any", method),
            adaptive=True,
            operators=operators,
            adaptive_cfg=AdaptiveConfig(rtol=0.0, atol=1e-8, dt_init=0.25),
        ),
    )
    schedule = _schedule(solver)
    assert schedule.rejected_attempts == (0, 0)
    assert schedule.step_sizes == ((0.25,), (0.25,))
    assert schedule.rhs_evaluations == (calls, calls)
    assert len(seen) == 2 * calls
    assert _final(solver) == pytest.approx(0.5)
