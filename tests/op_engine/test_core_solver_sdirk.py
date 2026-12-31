"""Public CoreSolver contracts for nonlinear Alexander SDIRK2 integration."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from op_engine import (
    Array,
    CoreSolver,
    DenseNewtonSolver,
    ModelCore,
    NewtonConfig,
    NonlinearConvergenceError,
    NonlinearIntegrationConvergenceError,
    NonlinearIntegrationDiagnostics,
    NonlinearMethodConfig,
    core_solver,
)
from op_engine.core_solver import (
    AdaptiveConfig,
    AdaptiveStepSchedule,
    RunConfig,
)
from op_engine.model_core import ModelCoreOptions

if TYPE_CHECKING:
    from collections.abc import Sequence


def _nonlinear_decay_config(
    *,
    adaptive: bool = False,
    newton: NewtonConfig | None = None,
    adaptive_config: AdaptiveConfig | None = None,
) -> RunConfig:
    """Return an SDIRK2 config for ``y'=-y**2``."""

    def jacobian(_time: float, state: Array) -> Array:
        xp = state.__array_namespace__()
        return cast(
            "Array",
            xp.reshape(xp.multiply(state, -2.0), (1, 1)),
        )

    return RunConfig(
        method="sdirk2",
        adaptive=adaptive,
        adaptive_cfg=adaptive_config or AdaptiveConfig(),
        nonlinear=NonlinearMethodConfig(
            rhs_jacobian=jacobian,
            solver=DenseNewtonSolver(
                newton or NewtonConfig(max_iterations=6, atol=1e-13)
            ),
        ),
    )


def _nonlinear_decay(_time: float, state: Array) -> Array:
    xp = state.__array_namespace__()
    return cast("Array", xp.negative(xp.multiply(state, state)))


def _integrate_nonlinear_decay(dt: float) -> float:
    """Integrate one scalar nonlinear decay problem through CoreSolver.

    Returns:
        Final scalar state at time one.
    """
    n_steps = round(1.0 / dt)
    times = np.linspace(0.0, 1.0, n_steps + 1)
    core = ModelCore(1, 1, times)
    core.set_initial_state(np.asarray([[1.0]]))

    diagnostics = CoreSolver(core).run(
        _nonlinear_decay,
        config=_nonlinear_decay_config(),
    )

    assert diagnostics is not None
    diagnostics.require_converged()
    return float(core.get_current_state()[0, 0])


def test_core_sdirk2_has_second_order_on_nonlinear_decay() -> None:
    """The selectable method retains the prototype's nonlinear formal order."""
    errors = [abs(_integrate_nonlinear_decay(dt) - 0.5) for dt in (0.1, 0.05, 0.025)]
    orders = [
        np.log(errors[index] / errors[index + 1]) / np.log(2.0) for index in range(2)
    ]

    assert min(orders) > 1.8


def test_core_sdirk2_damps_a_very_stiff_mode() -> None:
    """The public Alexander method remains L-stable on a large negative mode."""
    rate = -1000.0
    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[1.0]]))

    diagnostics = CoreSolver(core).run(
        lambda _time, state: cast("Array", np.multiply(state, rate)),
        config=RunConfig(
            method="sdirk2",
            nonlinear=NonlinearMethodConfig(
                rhs_jacobian=lambda _time, _state: cast("Array", np.asarray([[rate]]))
            ),
        ),
    )

    assert diagnostics is not None
    assert bool(diagnostics.converged.item())
    assert abs(float(core.get_current_state()[0, 0])) < 0.01


def test_fixed_sdirk2_returns_flat_array_diagnostics() -> None:
    """Fixed steps expose stable attempted-step and flattened-stage arrays."""
    core = ModelCore(1, 1, np.asarray([0.0, 0.1, 0.2]))
    core.set_initial_state(np.asarray([[1.0]]))
    solver = CoreSolver(core)

    diagnostics = solver.run(
        _nonlinear_decay,
        config=_nonlinear_decay_config(),
    )

    assert diagnostics is solver.last_nonlinear_diagnostics
    assert diagnostics is not None
    assert diagnostics.require_converged() is diagnostics
    assert diagnostics.converged.__array_namespace__() is np
    assert np.array_equal(diagnostics.step_accepted, [True, True])
    assert np.array_equal(diagnostics.stages_per_step, [2, 2])
    assert diagnostics.stage_converged.shape == (4,)
    assert diagnostics.residual_norm.shape == (4,)
    assert np.array_equal(diagnostics.iterations, [6, 6, 6, 6])


def test_fixed_eager_nonconvergence_raises_without_advancing_state() -> None:
    """Fixed eager failure preserves state and raises the exact stage error."""
    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[10.0]]))
    solver = CoreSolver(core)
    config = _nonlinear_decay_config(
        newton=NewtonConfig(max_iterations=1, rtol=0.0, atol=1e-14),
    )

    with pytest.raises(NonlinearConvergenceError):
        solver.run(_nonlinear_decay, config=config)

    assert core.current_step == 0
    assert np.array_equal(core.get_current_state(), [[10.0]])
    diagnostics = solver.last_nonlinear_diagnostics
    assert diagnostics is not None
    assert not bool(diagnostics.converged.item())
    assert np.array_equal(diagnostics.step_accepted, [False])


@pytest.mark.parametrize("n_steps", [4, 40])
@pytest.mark.parametrize("adaptive", [False, True])
def test_sdirk2_assembles_diagnostics_once_per_run(
    n_steps: int, monkeypatch: pytest.MonkeyPatch, *, adaptive: bool
) -> None:
    """Collection passes do not grow with the number of attempted steps (#363)."""
    collected: list[int] = []
    original = core_solver._collect_nonlinear_diagnostics  # noqa: SLF001

    def counted(
        reference: Array, records: Sequence[Any], *, complete: bool
    ) -> NonlinearIntegrationDiagnostics:
        collected.append(len(records))
        return original(reference, records, complete=complete)

    monkeypatch.setattr(core_solver, "_collect_nonlinear_diagnostics", counted)
    core = ModelCore(1, 1, np.linspace(0.0, 1.0, n_steps + 1))
    core.set_initial_state(np.asarray([[1.0]]))
    solver = CoreSolver(core)

    diagnostics = solver.run(
        _nonlinear_decay, config=_nonlinear_decay_config(adaptive=adaptive)
    )

    assert diagnostics is not None
    assert solver.last_nonlinear_diagnostics is diagnostics
    assert collected == [diagnostics.step_accepted.shape[0]]
    assert collected[0] >= n_steps


def test_unfinished_sdirk2_record_is_readable_during_and_after_a_failed_run() -> None:
    """Reads see every completed attempt, and a callback error keeps them."""
    core = ModelCore(1, 1, np.linspace(0.0, 1.0, 5))
    core.set_initial_state(np.asarray([[1.0]]))
    solver = CoreSolver(core)
    seen: list[int] = []

    def rhs(time: float, state: Array) -> Array:
        record = solver.last_nonlinear_diagnostics
        seen.append(0 if record is None else record.step_accepted.shape[0])
        assert record is None or not bool(record.converged.item())
        if time > 0.5:
            msg = "stop in the third step"
            raise LookupError(msg)
        return _nonlinear_decay(time, state)

    with pytest.raises(LookupError):
        solver.run(rhs, config=_nonlinear_decay_config())

    assert sorted(set(seen)) == [0, 1, 2]
    record = solver.last_nonlinear_diagnostics
    assert record is not None
    np.testing.assert_array_equal(record.step_sizes, [0.25, 0.25])
    np.testing.assert_array_equal(record.stages_per_step, [2, 2])
    assert not bool(record.converged.item())
    assert solver.last_nonlinear_diagnostics is record


@pytest.mark.parametrize("next_run", ["explicit", "replay"])
def test_failed_sdirk2_record_does_not_outlive_the_next_run(next_run: str) -> None:
    """Reusing a solver after a failure drops the failed run's record."""
    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[1.0]]))
    solver = CoreSolver(core)
    failing = _nonlinear_decay_config(newton=NewtonConfig(max_iterations=1, atol=1e-14))
    with pytest.raises(NonlinearConvergenceError):
        solver.run(_nonlinear_decay, config=failing)
    assert solver.last_nonlinear_diagnostics is not None

    if next_run == "explicit":
        solver.run(_nonlinear_decay, config=RunConfig(method="rk4"))
    else:

        def broken(_time: float, _state: Array) -> Array:
            raise LookupError

        config = _nonlinear_decay_config(adaptive=True)
        recorder = CoreSolver(ModelCore(1, 1, np.asarray([0.0, 1.0])))
        recorder.core.set_initial_state(np.asarray([[1.0]]))
        recorder.run(_nonlinear_decay, config=config)
        schedule = recorder.last_adaptive_schedule
        assert schedule is not None
        with pytest.raises(LookupError):
            solver.replay_adaptive_schedule(broken, schedule, config=config)

    assert solver.last_nonlinear_diagnostics is None


@pytest.mark.parametrize("adaptive", [False, True])
def test_failed_sdirk2_record_survives_jax_differentiation(*, adaptive: bool) -> None:
    """A failure under ``jax.grad`` leaves a readable record after the trace."""
    jax = pytest.importorskip("jax")
    solvers: list[CoreSolver] = []
    config = _nonlinear_decay_config(
        adaptive=adaptive,
        newton=NewtonConfig(max_iterations=1, atol=1e-14, rtol=0.0),
        adaptive_config=AdaptiveConfig(max_reject=3),
    )

    def loss(initial: Array) -> Array:
        core = ModelCore(1, 1, np.asarray([0.0, 0.5, 1.0]))
        core.set_initial_state(initial)
        solvers.append(CoreSolver(core))
        solvers[-1].run(_nonlinear_decay, config=config)
        return cast("Array", core.get_current_state().sum())

    with pytest.raises(RuntimeError):
        jax.grad(loss)(jax.numpy.ones((1, 1)))

    record = solvers[-1].last_nonlinear_diagnostics
    assert record is not None
    attempts = 3 if adaptive else 1
    np.testing.assert_array_equal(record.step_accepted, [False] * attempts)
    np.testing.assert_array_equal(record.step_converged, [False] * attempts)
    assert not bool(record.converged.item())


def test_reads_inside_an_inner_trace_do_not_leak_into_the_record() -> None:
    """A read under a callback's own ``jax.jit`` leaves later reads concrete."""
    jax = pytest.importorskip("jax")
    core = ModelCore(1, 1, np.asarray([0.0, 0.5, 1.0]))
    core.set_initial_state(jax.numpy.ones((1, 1)))
    solver = CoreSolver(core)

    def rhs(time: float, state: Array) -> Array:
        def inner(value: Array) -> Array:
            _ = solver.last_nonlinear_diagnostics
            return _nonlinear_decay(time, value)

        if time > 0.9:
            raise LookupError
        return cast("Array", jax.jit(inner)(state))

    with pytest.raises(LookupError):
        solver.run(rhs, config=_nonlinear_decay_config(newton=NewtonConfig(atol=1e-5)))

    record = solver.last_nonlinear_diagnostics
    assert record is not None
    assert np.all(np.isfinite(np.asarray(record.residual_norm)))


def test_live_adaptive_sdirk2_rejects_nonconvergence_then_recovers() -> None:
    """Ordinary Newton failure consumes rejection budget and reduces dt."""
    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[1.0]]))
    solver = CoreSolver(core)
    config = _nonlinear_decay_config(
        adaptive=True,
        newton=NewtonConfig(max_iterations=2, rtol=0.0, atol=1e-6),
        adaptive_config=AdaptiveConfig(
            rtol=1.0,
            atol=1.0,
            dt_init=1.0,
            max_reject=8,
        ),
    )

    diagnostics = solver.run(_nonlinear_decay, config=config)

    assert diagnostics is not None
    assert bool(diagnostics.converged.item())
    step_converged = np.asarray(diagnostics.step_converged)
    step_accepted = np.asarray(diagnostics.step_accepted)
    assert np.any(np.logical_and(~step_converged, ~step_accepted))
    assert np.all(step_converged[step_accepted])
    assert np.all(np.asarray(diagnostics.stages_per_step) == 6)
    assert solver.last_adaptive_schedule is not None
    assert core.current_step == 1


@pytest.mark.parametrize(
    "newton",
    [
        NewtonConfig(max_iterations=6, atol=1e-13, convergence="scaled"),
        NewtonConfig(max_iterations=6, atol=1e-13, early_exit=True),
    ],
)
def test_changed_newton_convergence_controls_invalidate_schedule(
    newton: NewtonConfig,
) -> None:
    """Replay rejects a mesh discovered with another Newton acceptance rule."""
    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[1.0]]))
    solver = CoreSolver(core)
    solver.run(_nonlinear_decay, config=_nonlinear_decay_config(adaptive=True))
    schedule = solver.last_adaptive_schedule
    assert schedule is not None
    target = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    target.set_initial_state(np.asarray([[1.0]]))

    with pytest.raises(ValueError, match="nonlinear_signature mismatch"):
        CoreSolver(target).replay_adaptive_schedule(
            _nonlinear_decay,
            schedule,
            config=_nonlinear_decay_config(adaptive=True, newton=newton),
        )


@pytest.mark.parametrize(
    ("newton", "recorded"),
    [
        (NewtonConfig(), ("8", "1e-08", "1e-10", "1.0")),
        (NewtonConfig(max_iterations=6, atol=1e-13), ("6", "1e-08", "1e-13", "1.0")),
    ],
)
def test_default_newton_controls_replay_schedules_recorded_before_them(
    newton: NewtonConfig, recorded: tuple[str, ...]
) -> None:
    """Signatures recorded on main at 3457cc3 still validate (#357)."""
    signature = ("op_engine.nonlinear_solver.DenseNewtonSolver", *recorded)
    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[1.0]]))
    solver = CoreSolver(core)
    config = _nonlinear_decay_config(adaptive=True, newton=newton)
    solver.run(_nonlinear_decay, config=config)
    schedule = solver.last_adaptive_schedule
    assert schedule is not None
    assert schedule.provenance is not None
    assert schedule.provenance.nonlinear_signature == signature
    legacy = replace(
        schedule,
        provenance=schedule.provenance._replace(nonlinear_signature=signature),
    )
    target = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    target.set_initial_state(np.asarray([[1.0]]))

    CoreSolver(target).replay_adaptive_schedule(_nonlinear_decay, legacy, config=config)

    np.testing.assert_array_equal(target.get_current_state(), core.get_current_state())


def test_adaptive_nonconvergence_honors_max_reject_without_state_change() -> None:
    """Repeated Newton failure stops at max_reject and never commits a state."""
    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[10.0]]))
    solver = CoreSolver(core)
    config = _nonlinear_decay_config(
        adaptive=True,
        newton=NewtonConfig(max_iterations=1, rtol=0.0, atol=1e-14),
        adaptive_config=AdaptiveConfig(dt_init=1.0, max_reject=2),
    )

    with pytest.raises(RuntimeError, match="Too many rejected steps"):
        solver.run(_nonlinear_decay, config=config)

    assert core.current_step == 0
    assert np.array_equal(core.get_current_state(), [[10.0]])
    diagnostics = solver.last_nonlinear_diagnostics
    assert diagnostics is not None
    assert diagnostics.step_accepted.shape == (2,)
    assert not np.any(np.asarray(diagnostics.step_accepted))


def test_adaptive_callback_exception_remains_fatal() -> None:
    """Model callback failures are not reclassified as timestep rejection."""

    class CallbackError(RuntimeError):
        """Sentinel model failure."""

    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[1.0]]))
    solver = CoreSolver(core)

    def broken_rhs(_time: float, _state: Array) -> Array:
        raise CallbackError

    with pytest.raises(CallbackError):
        solver.run(
            broken_rhs,
            config=_nonlinear_decay_config(adaptive=True),
        )

    assert core.current_step == 0


def test_adaptive_linear_algebra_exception_remains_fatal() -> None:
    """A singular Newton matrix is not reclassified as nonconvergence."""
    gamma = 1.0 - 1.0 / np.sqrt(2.0)
    core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
    core.set_initial_state(np.asarray([[1.0]]))

    with pytest.raises(np.linalg.LinAlgError):
        CoreSolver(core).run(
            lambda _time, state: cast("Array", np.ones_like(state)),
            config=RunConfig(
                method="sdirk2",
                adaptive=True,
                adaptive_cfg=AdaptiveConfig(dt_init=1.0),
                nonlinear=NonlinearMethodConfig(
                    rhs_jacobian=lambda _time, _state: cast(
                        "Array", np.asarray([[1.0 / gamma]])
                    )
                ),
            ),
        )

    assert core.current_step == 0


def test_numpy_and_jax_fixed_sdirk2_agree() -> None:
    """The same nonlinear stages preserve and agree across array namespaces."""
    jnp = pytest.importorskip("jax.numpy")

    def solve(*, use_jax: bool) -> tuple[np.ndarray, NonlinearIntegrationDiagnostics]:
        xp = jnp if use_jax else np
        dtype = np.float32
        core = ModelCore(
            1,
            1,
            np.asarray([0.0, 0.1, 0.2]),
            options=ModelCoreOptions(dtype=dtype),
        )
        core.set_initial_state(xp.asarray([[1.0]], dtype=dtype))
        diagnostics = CoreSolver(core).run(
            _nonlinear_decay,
            config=_nonlinear_decay_config(
                newton=NewtonConfig(max_iterations=6, rtol=1e-6, atol=1e-7)
            ),
        )
        assert diagnostics is not None
        return np.asarray(core.get_current_state()), diagnostics

    numpy_state, numpy_diagnostics = solve(use_jax=False)
    jax_state, jax_diagnostics = solve(use_jax=True)

    assert numpy_diagnostics.converged.__array_namespace__() is np
    assert jax_diagnostics.converged.__array_namespace__() is jnp
    assert np.allclose(jax_state, numpy_state, rtol=2e-6)
    assert np.allclose(
        np.asarray(jax_diagnostics.residual_norm),
        np.asarray(numpy_diagnostics.residual_norm),
        rtol=1e-4,
        atol=1e-7,
    )


def test_multidimensional_sdirk2_uses_full_flattened_jacobian() -> None:
    """A rank-two state is solved as one four-unknown nonlinear system."""
    initial = np.asarray([[1.0, 0.8], [0.6, 0.4]])
    core = ModelCore(
        2,
        2,
        np.asarray([0.0, 0.05]),
        options=ModelCoreOptions(dtype=np.float64),
    )
    core.set_initial_state(initial)

    def rhs(_time: float, state: Array) -> Array:
        return cast("Array", np.negative(np.multiply(state, state)))

    def full_jacobian(_time: float, state: Array) -> Array:
        diagonal = np.reshape(np.multiply(state, -2.0), (4,))
        return cast("Array", np.diag(diagonal))

    diagnostics = CoreSolver(core).run(
        rhs,
        config=RunConfig(
            method="sdirk2",
            nonlinear=NonlinearMethodConfig(rhs_jacobian=full_jacobian),
        ),
    )

    assert diagnostics is not None
    diagnostics.require_converged()
    assert core.get_current_state().shape == (2, 2)
    assert np.all(np.asarray(core.get_current_state()) < initial)


def test_sdirk2_rejects_operator_axis_jacobian_shape() -> None:
    """The nonlinear Jacobian cannot silently use operator-axis semantics."""
    core = ModelCore(2, 2, np.asarray([0.0, 0.05]))
    core.set_initial_state(np.ones((2, 2)))

    with pytest.raises(ValueError, match=r"flattened system shape \(4, 4\)"):
        CoreSolver(core).run(
            lambda _time, state: cast("Array", np.negative(state)),
            config=RunConfig(
                method="sdirk2",
                nonlinear=NonlinearMethodConfig(
                    rhs_jacobian=lambda _time, _state: cast(
                        "Array", np.negative(np.eye(2))
                    )
                ),
            ),
        )


def test_sdirk2_requires_separate_nonlinear_configuration() -> None:
    """The existing operator-axis Jacobian is not overloaded for SDIRK2."""
    core = ModelCore(1, 1, np.asarray([0.0, 0.1]))
    core.set_initial_state(np.asarray([[1.0]]))

    with pytest.raises(ValueError, match="NonlinearMethodConfig"):
        CoreSolver(core).run(
            _nonlinear_decay,
            config=RunConfig(
                method="sdirk2",
                jacobian=lambda _time, _state: np.asarray([[-2.0]]),
            ),
        )


def test_jax_compiled_replay_returns_diagnostics_and_gradients() -> None:
    """Frozen SDIRK meshes return native diagnostics under jit and grad."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    schedule = AdaptiveStepSchedule(
        output_times=(0.0, 0.5),
        step_sizes=((0.25, 0.25),),
    )

    def replay(
        rate: Array,
        initial: Array,
    ) -> tuple[Array, NonlinearIntegrationDiagnostics]:
        core = ModelCore(
            1,
            1,
            np.asarray([0.0, 0.5]),
            options=ModelCoreOptions(dtype=np.float32),
        )
        core.set_initial_state(jnp.reshape(initial, (1, 1)))

        def rhs(_time: float, state: Array) -> Array:
            return cast("Array", jnp.multiply(state, rate))

        def jacobian(_time: float, _state: Array) -> Array:
            return cast("Array", jnp.reshape(rate, (1, 1)))

        diagnostics = CoreSolver(core).replay_adaptive_schedule(
            rhs,
            schedule,
            config=RunConfig(
                method="sdirk2",
                adaptive=True,
                nonlinear=NonlinearMethodConfig(
                    rhs_jacobian=jacobian,
                    solver=DenseNewtonSolver(
                        NewtonConfig(max_iterations=3, rtol=1e-6, atol=1e-7)
                    ),
                ),
            ),
        )
        assert diagnostics is not None
        return cast("Array", core.get_current_state()[0, 0]), diagnostics

    rate = jnp.asarray(-0.4, dtype=jnp.float32)
    initial = jnp.asarray(1.2, dtype=jnp.float32)
    value, diagnostics = jax.jit(replay)(rate, initial)
    differentiated_value, gradients = jax.jit(
        jax.value_and_grad(lambda r, y: replay(r, y)[0], argnums=(0, 1))
    )(rate, initial)

    epsilon = 1e-3
    finite_rate = (
        replay(rate + epsilon, initial)[0] - replay(rate - epsilon, initial)[0]
    ) / (2.0 * epsilon)
    finite_initial = (
        replay(rate, initial + epsilon)[0] - replay(rate, initial - epsilon)[0]
    ) / (2.0 * epsilon)

    assert diagnostics.converged.__array_namespace__() is jnp
    assert bool(diagnostics.converged.item())
    assert np.array_equal(np.asarray(diagnostics.stages_per_step), [6, 6])
    assert np.allclose(differentiated_value, value, rtol=1e-6)
    assert np.allclose(gradients[0], finite_rate, rtol=2e-3, atol=2e-4)
    assert np.allclose(gradients[1], finite_initial, rtol=2e-3, atol=2e-4)


def test_failed_compiled_replay_can_be_invalidated_after_execution() -> None:
    """A frozen mesh reports failure on-device and raises only when inspected."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    schedule = AdaptiveStepSchedule(
        output_times=(0.0, 1.0),
        step_sizes=((1.0,),),
    )

    def replay(initial: Array) -> NonlinearIntegrationDiagnostics:
        core = ModelCore(
            1,
            1,
            np.asarray([0.0, 1.0], dtype=np.float32),
            options=ModelCoreOptions(dtype=np.float32),
        )
        core.set_initial_state(jnp.reshape(initial, (1, 1)))

        def rhs(_time: float, state: Array) -> Array:
            return cast("Array", jnp.negative(jnp.multiply(state, state)))

        def jacobian(_time: float, state: Array) -> Array:
            return cast("Array", jnp.reshape(jnp.multiply(state, -2.0), (1, 1)))

        diagnostics = CoreSolver(core).replay_adaptive_schedule(
            rhs,
            schedule,
            config=RunConfig(
                method="sdirk2",
                adaptive=True,
                nonlinear=NonlinearMethodConfig(
                    rhs_jacobian=jacobian,
                    solver=DenseNewtonSolver(
                        NewtonConfig(max_iterations=1, rtol=0.0, atol=1e-14)
                    ),
                ),
            ),
        )
        assert diagnostics is not None
        return diagnostics

    diagnostics = jax.jit(replay)(jnp.asarray(10.0, dtype=jnp.float32))

    assert not bool(diagnostics.converged.item())
    with pytest.raises(NonlinearIntegrationConvergenceError):
        diagnostics.require_converged()
