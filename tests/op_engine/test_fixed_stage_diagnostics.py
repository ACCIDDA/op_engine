"""Manufactured checks for opt-in functional fixed-step stage validity."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pytest

from op_engine import CoreSolver, FixedStageCheckConfig, ModelCore

if TYPE_CHECKING:
    from op_engine import Array


def _solver(n_cells: int = 1) -> CoreSolver:
    return CoreSolver(ModelCore(1, n_cells, np.array([0.0, 1.0])))


def test_positive_rk4_endpoint_conceals_negative_stages() -> None:
    """The stability polynomial and stage recursion give independent values."""
    solver = _solver()
    initial = np.array([[1.0]])

    def rhs(_time: object, state: Array) -> Array:
        return -4.0 * state

    ordinary, _ = solver.fixed_explicit_step(
        rhs, method="rk4", t=0.0, dt=1.0, y=initial
    )
    checked = solver.fixed_explicit_step_checked(
        rhs,
        method="rk4",
        t=0.0,
        dt=1.0,
        y=initial,
        checks=FixedStageCheckConfig(lower_bounds=((0, 0.0),)),
    )
    np.testing.assert_array_equal(ordinary, [[5.0]])
    np.testing.assert_array_equal(checked.state, ordinary)
    np.testing.assert_array_equal(checked.diagnostics.stage_states_finite, [True])
    np.testing.assert_array_equal(checked.diagnostics.stage_rhs_finite, [True])
    np.testing.assert_array_equal(checked.diagnostics.stage_rhs_domain_met, [True])
    np.testing.assert_array_equal(checked.diagnostics.stage_lower_bounds_met, [False])
    np.testing.assert_array_equal(checked.diagnostics.accepted_state_finite, [True])
    np.testing.assert_array_equal(checked.diagnostics.accepted_lower_bounds_met, [True])
    np.testing.assert_array_equal(checked.diagnostics.valid, [False])


def test_member_flags_and_nonfinite_rhs() -> None:
    """A finite accepted member remains distinct from a failed bank member."""
    solver = _solver(2)
    initial = np.ones((1, 2))
    rates = np.array([[4.0, 0.2]])
    checked = solver.fixed_explicit_step_checked(
        lambda _time, state: -rates * state,
        method="rk4",
        t=0.0,
        dt=1.0,
        y=initial,
        checks=FixedStageCheckConfig(lower_bounds=((0, 0.0),)),
    )
    np.testing.assert_array_equal(checked.diagnostics.valid, [False, True])
    np.testing.assert_allclose(checked.state[0], [5.0, np.exp(-0.2)], rtol=1e-4)

    with np.errstate(invalid="ignore"):
        failed = solver.fixed_explicit_step_checked(
            lambda _time, state: np.full_like(state, np.nan),
            method="rk4",
            t=0.0,
            dt=0.1,
            y=initial,
            checks=FixedStageCheckConfig(),
        )
    np.testing.assert_array_equal(failed.diagnostics.stage_rhs_finite, [False, False])
    np.testing.assert_array_equal(
        failed.diagnostics.stage_states_finite, [False, False]
    )
    np.testing.assert_array_equal(failed.diagnostics.valid, [False, False])


def test_nonfinite_stage_state_with_finite_rhs() -> None:
    """A finite constant RHS can still overflow a computed stage state."""
    solver = _solver()
    with np.errstate(over="ignore", invalid="ignore"):
        checked = solver.fixed_explicit_step_checked(
            lambda _time, state: np.ones_like(state),
            method="rk4",
            t=0.0,
            dt=1e308,
            y=np.array([[1e308]]),
            checks=FixedStageCheckConfig(),
        )
    np.testing.assert_array_equal(checked.diagnostics.stage_states_finite, [False])
    np.testing.assert_array_equal(checked.diagnostics.stage_rhs_finite, [True])
    np.testing.assert_array_equal(checked.diagnostics.accepted_state_finite, [False])
    np.testing.assert_array_equal(checked.diagnostics.valid, [False])


def test_torch_keeps_native_member_flags_and_unmodified_state() -> None:
    """An optional CPU backend retains its own Boolean flag namespace."""
    torch = pytest.importorskip("torch")
    solver = _solver(2)
    initial = torch.ones((1, 2), dtype=torch.float64)
    rates = torch.tensor([[4.0, 0.2]], dtype=torch.float64)

    def rhs(_time: object, state: Array) -> Array:
        return -rates * state

    plain, _ = solver.fixed_explicit_step(rhs, method="rk4", t=0.0, dt=1.0, y=initial)
    checked = solver.fixed_explicit_step_checked(
        rhs,
        method="rk4",
        t=0.0,
        dt=1.0,
        y=initial,
        checks=FixedStageCheckConfig(lower_bounds=((0, 0.0),)),
    )
    assert isinstance(checked.diagnostics.valid, torch.Tensor)
    assert checked.diagnostics.valid.tolist() == [False, True]
    assert torch.equal(checked.state, plain)


@pytest.mark.parametrize("method", ["euler", "heun", "rk4", "dopri5"])
def test_enabled_path_preserves_finite_state_and_fsal(method: str) -> None:
    """Opt-in checks do not change any of the existing explicit kernels."""
    solver = _solver()
    initial = np.array([[2.0]])

    def rhs(_time: object, state: Array) -> Array:
        return -0.3 * state

    plain = solver.fixed_explicit_step(rhs, method=method, t=0.0, dt=0.1, y=initial)
    checked = solver.fixed_explicit_step_checked(
        rhs,
        method=method,
        t=0.0,
        dt=0.1,
        y=initial,
        checks=FixedStageCheckConfig(lower_bounds=((0, 0.0),)),
    )
    np.testing.assert_array_equal(checked.state, plain[0])
    if method == "dopri5":
        np.testing.assert_array_equal(checked.first_stage, plain[1])
    else:
        assert checked.first_stage is plain[1] is None
    np.testing.assert_array_equal(checked.diagnostics.valid, [True])


def test_euler_and_cached_fsal_are_checked() -> None:
    """The initial state and a reused derivative are part of the record."""
    solver = _solver()
    initial = np.array([[-1.0]])
    euler = solver.fixed_explicit_step_checked(
        lambda _time, state: np.zeros_like(state),
        method="euler",
        t=0.0,
        dt=0.1,
        y=initial,
        checks=FixedStageCheckConfig(lower_bounds=((0, 0.0),)),
    )
    np.testing.assert_array_equal(euler.diagnostics.stage_lower_bounds_met, [False])
    np.testing.assert_array_equal(euler.diagnostics.accepted_lower_bounds_met, [False])

    with np.errstate(invalid="ignore"):
        cached = solver.fixed_explicit_step_checked(
            lambda _time, state: -state,
            method="dopri5",
            t=0.0,
            dt=0.1,
            y=np.array([[1.0]]),
            first_stage=np.array([[np.nan]]),
            checks=FixedStageCheckConfig(),
        )
    np.testing.assert_array_equal(cached.diagnostics.stage_rhs_finite, [False])


@pytest.mark.parametrize(
    ("middle_value", "expected"),
    [(0.0, 0), (np.nextafter(0.0, 1.0), 1), (-1.0, 0), (np.nan, 0)],
)
def test_rk4_strict_rhs_domain_interior_stage(
    middle_value: float, expected: int
) -> None:
    """An interior-stage RHS may fail while the accepted state stays positive."""
    solver = _solver()
    initial = np.array([[1.0]])

    def rhs(time: float, state: Array) -> Array:
        return np.full_like(state, middle_value if time == 0.5 else 1.0)

    with np.errstate(invalid="ignore"):
        checked = solver.fixed_explicit_step_checked(
            rhs,
            method="rk4",
            t=0.0,
            dt=1.0,
            y=initial,
            checks=FixedStageCheckConfig(rhs_strict_lower_bounds=((0, 0.0),)),
        )
    np.testing.assert_array_equal(checked.diagnostics.stage_rhs_domain_met, [expected])
    if np.isfinite(middle_value):
        np.testing.assert_array_equal(checked.diagnostics.stage_rhs_finite, [True])
        assert checked.state[0, 0] > 0.0
    else:
        np.testing.assert_array_equal(checked.diagnostics.stage_rhs_finite, [False])


def test_analytically_positive_rhs_underflows_at_internal_stage() -> None:
    """A positive exponential rounds to zero without a nonfinite RHS."""
    solver = _solver()
    initial = np.array([[1.0]])

    def rhs(time: float, state: Array) -> Array:
        return np.full_like(state, np.exp(-2000.0 * time))

    with np.errstate(under="ignore"):
        checked = solver.fixed_explicit_step_checked(
            rhs,
            method="rk4",
            t=0.0,
            dt=1.0,
            y=initial,
            checks=FixedStageCheckConfig(rhs_strict_lower_bounds=((0, 0.0),)),
        )
    np.testing.assert_array_equal(checked.diagnostics.stage_rhs_finite, [True])
    np.testing.assert_array_equal(checked.diagnostics.stage_rhs_domain_met, [False])
    np.testing.assert_array_equal(checked.diagnostics.accepted_state_finite, [True])
    assert checked.state[0, 0] > 0.0


def test_strict_rhs_domain_checks_initial_and_cached_fsal_stages() -> None:
    """Both newly evaluated and reused first derivatives are inspected."""
    solver = _solver()
    checks = FixedStageCheckConfig(rhs_strict_lower_bounds=((0, 0.0),))
    initial = np.array([[1.0]])
    zero_initial = solver.fixed_explicit_step_checked(
        lambda time, state: np.full_like(state, time),
        method="rk4",
        t=0.0,
        dt=0.1,
        y=initial,
        checks=checks,
    )
    np.testing.assert_array_equal(
        zero_initial.diagnostics.stage_rhs_domain_met, [False]
    )
    cached = solver.fixed_explicit_step_checked(
        lambda _time, state: np.ones_like(state),
        method="dopri5",
        t=0.0,
        dt=0.1,
        y=initial,
        first_stage=np.zeros_like(initial),
        checks=checks,
    )
    np.testing.assert_array_equal(cached.diagnostics.stage_rhs_finite, [True])
    np.testing.assert_array_equal(cached.diagnostics.stage_rhs_domain_met, [False])


def test_strict_rhs_domain_is_per_member_and_opt_in() -> None:
    """A disabled policy passes and an enabled one preserves numerical values."""
    solver = _solver(2)
    initial = np.ones((1, 2))

    def rhs(_time: object, state: Array) -> Array:
        return np.broadcast_to(np.array([[0.0, 0.1]]), state.shape)

    plain, plain_fsal = solver.fixed_explicit_step(
        rhs, method="rk4", t=0.0, dt=0.2, y=initial
    )
    disabled = solver.fixed_explicit_step_checked(
        rhs,
        method="rk4",
        t=0.0,
        dt=0.2,
        y=initial,
        checks=FixedStageCheckConfig(),
    )
    enabled = solver.fixed_explicit_step_checked(
        rhs,
        method="rk4",
        t=0.0,
        dt=0.2,
        y=initial,
        checks=FixedStageCheckConfig(rhs_strict_lower_bounds=((0, 0.0),)),
    )
    np.testing.assert_array_equal(disabled.state, plain)
    np.testing.assert_array_equal(enabled.state, plain)
    assert disabled.first_stage is enabled.first_stage is plain_fsal is None
    np.testing.assert_array_equal(
        disabled.diagnostics.stage_rhs_domain_met, [True, True]
    )
    np.testing.assert_array_equal(
        enabled.diagnostics.stage_rhs_domain_met, [False, True]
    )
    np.testing.assert_array_equal(enabled.diagnostics.stage_rhs_finite, [True, True])


def test_rhs_bound_validation_and_range() -> None:
    """Static RHS component policies reject malformed or absent components."""
    for pairs, error in [
        (((0, 0.0), (0, 1.0)), ValueError),
        (((-1, 0.0),), ValueError),
        (((True, 0.0),), ValueError),
        (((0, True),), TypeError),
        (((0, float("inf")),), ValueError),
    ]:
        with pytest.raises(error):
            FixedStageCheckConfig(rhs_strict_lower_bounds=pairs)
    with pytest.raises(ValueError, match="RHS strict lower-bound index"):
        _solver().fixed_explicit_step_checked(
            lambda _time, state: state,
            method="rk4",
            t=0.0,
            dt=0.1,
            y=np.ones((1, 1)),
            checks=FixedStageCheckConfig(rhs_strict_lower_bounds=((1, 0.0),)),
        )


@pytest.mark.parametrize(
    ("bounds", "error"),
    [
        (((0, 0.0), (0, 1.0)), ValueError),
        (((-1, 0.0),), ValueError),
        (((0, float("nan")),), ValueError),
        (((True, 0.0),), ValueError),
        (((0, True),), TypeError),
    ],
)
def test_config_rejects_invalid_bounds(bounds: tuple, error: type[Exception]) -> None:
    """Malformed component and threshold declarations fail before stepping."""
    with pytest.raises(error):
        FixedStageCheckConfig(lower_bounds=bounds)


def test_checked_step_refuses_out_of_range_bound_and_mismatched_state() -> None:
    """The checked API validates its own static component and shape contract."""
    solver = _solver()
    with pytest.raises(ValueError, match="index exceeds"):
        solver.fixed_explicit_step_checked(
            lambda _time, state: state,
            method="rk4",
            t=0.0,
            dt=0.1,
            y=np.ones((1, 1)),
            checks=FixedStageCheckConfig(lower_bounds=((1, 0.0),)),
        )
    with pytest.raises(ValueError, match="state shape"):
        solver.fixed_explicit_step_checked(
            lambda _time, state: state,
            method="rk4",
            t=0.0,
            dt=0.1,
            y=np.ones((1, 2)),
            checks=FixedStageCheckConfig(),
        )


def test_jax_jit_scan_vmap_and_state_gradients() -> None:
    """Flags stay native while checked and plain state derivatives coincide."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    solver = _solver()
    checks = FixedStageCheckConfig(lower_bounds=((0, 0.0),))
    with jax.enable_x64():

        def solve(rate: Array, *, checked: bool) -> tuple[Array, Array]:
            initial = jnp.array([[1.0]])

            def advance(
                carry: tuple[Array, Array], _: object
            ) -> tuple[tuple[Array, Array], None]:
                state, valid = carry

                def rhs(_time: object, value: Array) -> Array:
                    return -rate * value

                if checked:
                    step = solver.fixed_explicit_step_checked(
                        rhs, method="rk4", t=0.0, dt=0.1, y=state, checks=checks
                    )
                    return (step.state, valid & step.diagnostics.valid), None
                next_state, _ = solver.fixed_explicit_step(
                    rhs, method="rk4", t=0.0, dt=0.1, y=state
                )
                return (next_state, valid), None

            (state, valid), _ = jax.lax.scan(
                advance, (initial, jnp.array([True])), None, length=3
            )
            return state[0, 0], valid

        rates = jnp.array([0.2, 0.5])
        checked_values, flags = jax.jit(
            jax.vmap(lambda rate: solve(rate, checked=True))
        )(rates)
        plain_values, _ = jax.jit(jax.vmap(lambda rate: solve(rate, checked=False)))(
            rates
        )
        np.testing.assert_array_equal(checked_values, plain_values)
        np.testing.assert_array_equal(flags, [[True], [True]])
        checked_grad = jax.jit(
            jax.vmap(jax.grad(lambda rate: solve(rate, checked=True)[0]))
        )(rates)
        plain_grad = jax.jit(
            jax.vmap(jax.grad(lambda rate: solve(rate, checked=False)[0]))
        )(rates)
        np.testing.assert_array_equal(checked_grad, plain_grad)

        def one_step(rate: Array) -> tuple[Array, Array]:
            state = jnp.array([[1.0]])
            step = solver.fixed_explicit_step_checked(
                lambda _time, value: -rate * value,
                method="rk4",
                t=0.0,
                dt=1.0,
                y=state,
                checks=checks,
            )
            return step.state[0, 0], step.diagnostics.valid

        endpoints, stage_flags = jax.jit(jax.vmap(one_step))(jnp.array([0.2, 4.0]))
        np.testing.assert_allclose(endpoints, [np.exp(-0.2), 5.0], rtol=1e-4)
        np.testing.assert_array_equal(stage_flags, [[True], [False]])


def test_jax_strict_rhs_domain_jit_scan_vmap_gradients() -> None:
    """Open-domain flags remain native and leave eligible state gradients alone."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    solver = _solver()
    checks = FixedStageCheckConfig(rhs_strict_lower_bounds=((0, 0.0),))
    with jax.enable_x64():

        def solve(rate: Array, *, checked: bool) -> tuple[Array, Array]:
            def advance(
                carry: tuple[Array, Array], _: object
            ) -> tuple[tuple[Array, Array], None]:
                state, valid = carry

                def rhs(_time: object, value: Array) -> Array:
                    return rate * value

                if checked:
                    step = solver.fixed_explicit_step_checked(
                        rhs, method="rk4", t=0.0, dt=0.1, y=state, checks=checks
                    )
                    return (
                        step.state,
                        valid & step.diagnostics.stage_rhs_domain_met,
                    ), None
                next_state, _ = solver.fixed_explicit_step(
                    rhs, method="rk4", t=0.0, dt=0.1, y=state
                )
                return (next_state, valid), None

            (state, valid), _ = jax.lax.scan(
                advance, (jnp.array([[1.0]]), jnp.array([True])), None, length=3
            )
            return state[0, 0], valid

        rates = jnp.array([0.0, 0.2, 0.5])
        checked_values, flags = jax.jit(
            jax.vmap(lambda rate: solve(rate, checked=True))
        )(rates)
        plain_values, _ = jax.jit(jax.vmap(lambda rate: solve(rate, checked=False)))(
            rates
        )
        np.testing.assert_array_equal(checked_values, plain_values)
        np.testing.assert_array_equal(flags, [[False], [True], [True]])
        checked_grad = jax.jit(
            jax.vmap(jax.grad(lambda rate: solve(rate, checked=True)[0]))
        )(rates)
        plain_grad = jax.jit(
            jax.vmap(jax.grad(lambda rate: solve(rate, checked=False)[0]))
        )(rates)
        np.testing.assert_array_equal(checked_grad, plain_grad)
