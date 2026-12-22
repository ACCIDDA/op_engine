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
