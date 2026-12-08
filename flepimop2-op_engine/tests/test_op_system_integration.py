# flepimop2-op_engine: Operator-Partitioned Engine Provider for flepimop2
# Copyright (C) 2026  Joshua Macdonald, Carl Pearson, Timothy Willard
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""End-to-end coverage of the op_system to op_engine provider boundary."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
from flepimop2.axis import Axis, AxisCollection, ResolvedShape
from flepimop2.backend.abc import BackendABC
from flepimop2.configuration import SimulateSpecificationModel
from flepimop2.parameter.abc import ParameterValue
from flepimop2.parameter.sparse_table import SparseTableParameter
from flepimop2.simulator import Simulator
from flepimop2.system.op_system import OpSystemSystem
from flepimop2.typing import StateChangeEnum
from op_engine import FiringRecorder, SSASample
from op_engine.matrix_ops import build_advection_matrix, build_diffusion_matrix

import flepimop2.engine.op_engine as provider
from flepimop2 import typing as flepi_typing
from flepimop2.engine.op_engine import (
    ExecutionMode,
    OpEngineEngineConfig,
    OpEngineFlepimop2Engine,
    SolverMethod,
    StateLayout,
    StochasticMethod,
)

if TYPE_CHECKING:
    from flepimop2.meta import RunMeta
    from flepimop2.typing import Array, Float64NDArray
    from op_system.compile import CompiledReaction, StateDict


class _NoopBackend(BackendABC, module="test_op_system_noop"):
    """Persistence sink for provider orchestration tests."""

    def _save(self, data: Array, run_meta: RunMeta) -> None:
        """Accept the result without changing it."""

    def _read(self, run_meta: RunMeta) -> Float64NDArray:
        """Reading is outside these tests' scope."""
        msg = "The no-op test backend does not store results."
        raise NotImplementedError(msg)


def _scalar(value: float) -> ParameterValue:
    """Build a scalar parameter value.

    Returns:
        A scalar NumPy parameter value with no named axes.
    """
    return ParameterValue(np.asarray(value, dtype=np.float64), ResolvedShape())


def _engine() -> OpEngineFlepimop2Engine:
    """Build the fixed-step engine used by these integration tests.

    Returns:
        A Heun-configured op_engine provider.
    """
    return OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.HEUN),
    )


def test_simulator_runs_real_op_system_with_shared_seed_parameter() -> None:
    """Simulator resolves an empty model_state through op_system metadata."""
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "state": ["S", "I", "R"],
            "equations": {
                "S": "-rate * S",
                "I": "rate * S",
                "R": "0 * R",
            },
            "initial_state": {"S": "population", "I": "zero", "R": "zero"},
        }
    )
    simulator = Simulator(
        system,
        _engine(),
        _NoopBackend(),
        simulate_config=SimulateSpecificationModel(times=[0.0, 0.5]),
    )

    result = simulator.run(
        initial_state={},
        params={
            "population": _scalar(10.0),
            "zero": _scalar(0.0),
            "rate": _scalar(0.1),
        },
    )

    np.testing.assert_allclose(
        result,
        np.asarray([[0.0, 10.0, 0.0, 0.0], [0.5, 9.5125, 0.4875, 0.0]]),
        rtol=0.0,
        atol=1e-14,
    )


@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_simulator_preserves_parameter_namespace_for_any_backend(
    backend: str,
) -> None:
    """The pending flepimop2 broker preserves inputs for the portable engine."""
    if not hasattr(flepi_typing, "ArrayBackend"):
        pytest.skip(
            "This simulator broker contract requires the newer FlepiMoP array API."
        )
    xp = pytest.importorskip("jax.numpy") if backend == "jax" else np

    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "state": ["X"],
            "equations": {"X": "rate * X"},
            "initial_state": {"X": "seed"},
        }
    )
    engine = _engine()
    simulator = Simulator(
        system,
        engine,
        _NoopBackend(),
        simulate_config=SimulateSpecificationModel(times=[0.0, 0.5]),
    )
    shape = ResolvedShape()

    result = simulator.run(
        initial_state={},
        params={
            "seed": ParameterValue(xp.asarray(2.0), shape),
            "rate": ParameterValue(xp.asarray(-0.1), shape),
        },
    )

    assert engine.backend is flepi_typing.ArrayBackend.ANY
    assert result.__array_namespace__() is xp
    if backend == "jax":
        jax = pytest.importorskip("jax")
        assert isinstance(result, jax.Array)
    np.testing.assert_allclose(
        np.asarray(result),
        np.asarray([[0.0, 2.0], [0.5, 1.9025]]),
        rtol=0.0,
        atol=1e-6,
    )


def test_prepared_execution_keeps_op_system_parameters_dynamic() -> None:
    """The prepared provider binds op_system once without freezing values."""
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "state": ["X"],
            "equations": {"X": "rate * X"},
            "initial_state": {"X": "seed"},
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.RK4,
            fixed_max_step=0.1,
        ),
    )
    times = np.asarray([0.0, 0.5, 1.0], dtype=np.float64)
    sample_params = {"seed": _scalar(1.0), "rate": _scalar(0.2)}
    prepared = engine.prepare(system, times, {}, sample_params)
    dynamic = prepared(
        {},
        {
            "seed": np.asarray(2.0),
            "rate": np.asarray(-0.1),
        },
    )
    ordinary = engine.run(
        system,
        times,
        {},
        {"seed": _scalar(2.0), "rate": _scalar(-0.1)},
    )

    np.testing.assert_allclose(dynamic, ordinary, rtol=0.0, atol=1e-14)
    assert dynamic[-1, 1] == pytest.approx(2.0 * np.exp(-0.1), rel=1e-6)


def test_pytree_layout_preserves_numpy_namespace() -> None:
    """Structured execution remains Array-API based outside the JAX block path."""
    axes = AxisCollection({
        "loc": Axis(
            name="loc",
            kind="categorical",
            size=2,
            labels=("a", "b"),
        ),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [{"name": "loc", "coords": ["a", "b"]}],
            "state": ["X[loc]"],
            "equations": {"X[loc]": "-rate * X[loc]"},
            "initial_state": {
                "X[loc]": {"shaped": "x0", "axes": ["loc"]},
            },
        }
    )
    times = np.asarray([0.0, 0.5], dtype=np.float64)
    params = {
        "x0": ParameterValue(np.asarray([1.0, 2.0]), axes.resolve_shape(("loc",))),
        "rate": _scalar(0.1),
    }
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(state_layout=StateLayout.PYTREE),
    )
    result = engine.run(
        system,
        times,
        {},
        params,
        model_state=system.model_state(axes),
    )
    prepared = engine.prepare(
        system,
        times,
        {},
        params,
        model_state=system.model_state(axes),
    )
    prepared_result = prepared.run({}, params)

    assert result.__array_namespace__() is np
    assert prepared_result.__array_namespace__() is np
    np.testing.assert_allclose(prepared_result, result, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(
        result,
        np.asarray([[0.0, 1.0, 2.0], [0.5, 0.95125, 1.9025]]),
        rtol=0.0,
        atol=1e-14,
    )


def test_simulator_schedule_supports_compact_jitted_replay() -> None:  # noqa: PLR0914
    """A Simulator discovery mesh supports conditional JAX provider gradients."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "state": ["X"],
            "equations": {"X": "rate * X"},
            "initial_state": {"X": "seed"},
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.DOPRI5,
            adaptive=True,
            rtol=1e-6,
            atol=1e-8,
        ),
    )
    times = np.asarray([0.0, 0.25, 0.7, 1.0], dtype=np.float64)
    simulator = Simulator(
        system,
        engine,
        _NoopBackend(),
        simulate_config=SimulateSpecificationModel(times=times.tolist()),
    )
    shape = ResolvedShape()
    rate = jnp.asarray(-0.3, dtype=jnp.float32)
    initial = jnp.asarray(1.2, dtype=jnp.float32)

    discovered = simulator.run(
        initial_state={},
        params={
            "seed": ParameterValue(initial, shape),
            "rate": ParameterValue(rate, shape),
        },
    )
    schedule = engine.last_adaptive_schedule
    assert schedule is not None
    assert schedule.method is SolverMethod.DOPRI5
    assert schedule.context_signature is not None
    assert discovered.__array_namespace__() is jnp

    def replay(replay_rate: Array, replay_initial: Array) -> Array:
        result = engine.run(
            system,
            times,
            {},
            {
                "seed": ParameterValue(replay_initial, shape),
                "rate": ParameterValue(replay_rate, shape),
            },
            adaptive_schedule=schedule,
        )
        return result[-1, 1]

    replay_jaxpr = jax.make_jaxpr(replay)(rate, initial)
    scan_equations = [
        equation
        for equation in replay_jaxpr.jaxpr.eqns
        if equation.primitive.name == "scan"
    ]
    value, gradients = jax.jit(jax.value_and_grad(replay, argnums=(0, 1)))(
        rate,
        initial,
    )
    expected_factor = np.exp(float(rate))
    expected_value = float(initial) * expected_factor

    assert value == pytest.approx(expected_value, rel=2e-5)
    assert gradients[0] == pytest.approx(expected_value, rel=3e-5)
    assert gradients[1] == pytest.approx(expected_factor, rel=3e-5)
    assert len(scan_equations) == 1

    changed_system = OpSystemSystem(
        spec={
            "kind": "expr",
            "state": ["X"],
            "equations": {"X": "2 * rate * X"},
            "initial_state": {"X": "seed"},
        }
    )
    with pytest.raises(ValueError, match="context does not match"):
        engine.run(
            changed_system,
            times,
            {},
            {
                "seed": ParameterValue(initial, shape),
                "rate": ParameterValue(rate, shape),
            },
            adaptive_schedule=schedule,
        )


def test_routing_sparse_table_and_shaped_initial_state_run_end_to_end() -> None:
    """A routed op_system RHS consumes sparse_table and shaped state metadata."""
    axes = AxisCollection({
        "vax": Axis(name="vax", kind="categorical", size=2, labels=("u", "v")),
        "imm": Axis(name="imm", kind="categorical", size=2, labels=("x0", "x1")),
    })
    system = OpSystemSystem(
        spec={
            "kind": "transitions",
            "axes": [
                {"name": "vax", "coords": ["u", "v"]},
                {"name": "imm", "coords": ["x0", "x1"]},
            ],
            "state": ["X[vax, imm]"],
            "transitions": [
                {
                    "from": "X[vax=u, imm:i]",
                    "to": "X[vax=v, imm:j]",
                    "rate": "eta[imm:i, imm:j]",
                }
            ],
            "initial_state": {
                "X[vax, imm]": {
                    "shaped": "x_init",
                    "axes": ["vax", "imm"],
                }
            },
        }
    )
    requests = system.requested_parameters(axes)
    eta = SparseTableParameter(
        indices=("imm", "imm"),
        entries=[
            {"index": ["x0", "x1"], "value": 0.5},
            {"index": ["x1", "x0"], "value": 0.25},
        ],
    ).sample(axes=axes, request=requests["eta"])
    x_init = ParameterValue(
        np.asarray([[2.0, 4.0], [0.0, 0.0]], dtype=np.float64),
        axes.resolve_shape(("vax", "imm")),
    )
    params = {"eta": eta, "x_init": x_init}
    y0 = np.asarray([2.0, 4.0, 0.0, 0.0], dtype=np.float64)
    stepper = system.bind(params={name: value.value for name, value in params.items()})
    rhs_start = stepper(np.float64(0.0), y0)
    predictor = y0 + 0.5 * rhs_start
    rhs_end = stepper(np.float64(0.5), predictor)
    expected = y0 + 0.25 * (rhs_start + rhs_end)

    result = _engine().run(
        system,
        np.asarray([0.0, 0.5], dtype=np.float64),
        {},
        params,
        model_state=system.model_state(axes),
    )

    np.testing.assert_allclose(result[0, 1:], y0, rtol=0.0, atol=0.0)
    np.testing.assert_allclose(result[1, 1:], expected, rtol=0.0, atol=1e-14)


def test_axis_kernel_generator_runs_as_flat_imex_operator() -> None:
    """A typed row-source generator drives a real op_system IMEX solve."""
    axes = AxisCollection({
        "imm": Axis(
            name="imm",
            kind="ordinal",
            size=3,
            labels=("x0", "x1", "x2"),
        ),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [
                {
                    "name": "imm",
                    "type": "ordinal",
                    "coords": ["x0", "x1", "x2"],
                }
            ],
            "state": ["X[imm]"],
            "equations": {"X[imm]": "0 * X[imm]"},
            "initial_state": {
                "X[imm]": {"shaped": "x_init", "axes": ["imm"]},
            },
            "operators": [
                {
                    "kind": "axis_kernel",
                    "axis": "imm",
                    "velocity": 0.5,
                    "kernel": {
                        "form": "generator",
                        "params": {"matrix": "G"},
                        "param_axes": {"G": ["imm", "imm"]},
                    },
                }
            ],
        }
    )
    generator = np.asarray(
        [[-1.0, 1.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    y0 = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    params = {
        "G": ParameterValue(generator, axes.resolve_shape(("imm", "imm"))),
        "x_init": ParameterValue(y0, axes.resolve_shape(("imm",))),
    }
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.IMEX_EULER),
    )

    assert engine.validate_system(system) is None
    result = engine.run(
        system,
        np.asarray([0.0, 0.2], dtype=np.float64),
        {},
        params,
        model_state=system.model_state(axes),
    )

    base_operator = 0.5 * generator.T
    half_step_left = np.eye(3) - 0.1 * base_operator
    expected = np.linalg.solve(half_step_left, y0)
    expected = np.linalg.solve(half_step_left, expected)
    np.testing.assert_allclose(result[1, 1:], expected, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(result[1, 1:].sum(), 1.0, rtol=0.0, atol=1e-14)


def test_axis_kernel_parameters_are_jittable_and_differentiable() -> None:  # noqa: PLR0914
    """Typed operator parameters remain dynamic through the JAX IMEX path."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    axes = AxisCollection({
        "imm": Axis(
            name="imm",
            kind="ordinal",
            size=2,
            labels=("x0", "x1"),
        ),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [
                {
                    "name": "imm",
                    "type": "ordinal",
                    "coords": ["x0", "x1"],
                }
            ],
            "state": ["X[imm]"],
            "equations": {"X[imm]": "0 * X[imm]"},
            "initial_state": {
                "X[imm]": {"shaped": "x_init", "axes": ["imm"]},
            },
            "operators": [
                {
                    "kind": "axis_kernel",
                    "axis": "imm",
                    "velocity": "speed",
                    "kernel": {
                        "form": "generator",
                        "params": {"matrix": "G"},
                        "param_axes": {"G": ["imm", "imm"]},
                    },
                }
            ],
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.IMEX_EULER),
    )
    times = np.asarray([0.0, 0.2], dtype=np.float64)
    scalar_shape = ResolvedShape()
    generator_shape = axes.resolve_shape(("imm", "imm"))
    state_shape = axes.resolve_shape(("imm",))
    generator_template = jnp.asarray([[-1.0, 1.0], [0.0, 0.0]], dtype=jnp.float32)
    initial = jnp.asarray([1.0, 0.0], dtype=jnp.float32)

    def final_target(speed: object, generator_rate: object) -> object:
        generator = generator_template * generator_rate
        result = engine.run(
            system,
            times,
            {},
            {
                "speed": ParameterValue(speed, scalar_shape),
                "G": ParameterValue(generator, generator_shape),
                "x_init": ParameterValue(initial, state_shape),
            },
            model_state=system.model_state(axes),
        )
        return result[-1, 2]

    speed = jnp.asarray(0.5, dtype=jnp.float32)
    generator_rate = jnp.asarray(1.2, dtype=jnp.float32)
    value, derivatives = jax.jit(jax.value_and_grad(final_target, argnums=(0, 1)))(
        speed, generator_rate
    )
    decay = 1.0 + 0.1 * float(speed) * float(generator_rate)
    expected_value = 1.0 - decay**-2
    expected_speed_derivative = 0.2 * float(generator_rate) * decay**-3
    expected_generator_derivative = 0.2 * float(speed) * decay**-3

    assert value == pytest.approx(expected_value, rel=2e-5)
    assert derivatives[0] == pytest.approx(expected_speed_derivative, rel=2e-5)
    assert derivatives[1] == pytest.approx(expected_generator_derivative, rel=2e-5)


def test_jump_integral_runs_real_op_system_imex_integration() -> None:
    """Typed jump metadata flows through op_system into a conservative solve."""
    axes = AxisCollection({
        "imm": Axis(
            name="imm",
            kind="ordinal",
            size=3,
            labels=("x0", "x1", "x2"),
        ),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [
                {
                    "name": "imm",
                    "type": "ordinal",
                    "coords": ["x0", "x1", "x2"],
                }
            ],
            "state": ["X[imm]"],
            "equations": {"X[imm]": "0 * X[imm]"},
            "initial_state": {
                "X[imm]": {"shaped": "x_init", "axes": ["imm"]},
            },
            "operators": [
                {
                    "kind": "jump_integral",
                    "axis": "imm",
                    "rate": "nu",
                    "direction": "up",
                    "bc": "reflecting",
                    "kernel": {
                        "form": "matrix",
                        "params": {"matrix": "J"},
                        "param_axes": {"J": ["imm", "imm"]},
                    },
                }
            ],
        }
    )
    kernel = np.asarray(
        [[0.0, 1.0, 0.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    generator = np.asarray(
        [[-1.0, 1.0, 0.0], [0.0, -2.0, 2.0], [0.0, 0.0, 0.0]],
        dtype=np.float64,
    )
    initial = np.asarray([1.0, 0.0, 0.0], dtype=np.float64)
    params = {
        "J": ParameterValue(kernel, axes.resolve_shape(("imm", "imm"))),
        "nu": ParameterValue(np.asarray(0.5), ResolvedShape()),
        "x_init": ParameterValue(initial, axes.resolve_shape(("imm",))),
    }
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.IMEX_EULER),
    )

    assert system.option("axis_types", None)["imm"] == "ordinal"
    assert engine.validate_system(system) is None
    result = engine.run(
        system,
        np.asarray([0.0, 0.2], dtype=np.float64),
        {},
        params,
        model_state=system.model_state(axes),
    )

    base_operator = 0.5 * generator.T
    half_step_left = np.eye(3) - 0.1 * base_operator
    expected = np.linalg.solve(half_step_left, initial)
    expected = np.linalg.solve(half_step_left, expected)
    np.testing.assert_allclose(result[1, 1:], expected, rtol=0.0, atol=1e-14)
    np.testing.assert_allclose(result[1, 1:].sum(), 1.0, rtol=0.0, atol=1e-14)


def test_jump_integral_parameters_are_jittable_and_differentiable() -> None:  # noqa: PLR0914
    """Real jump-integral IMEX solves retain rate and kernel gradients."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    axes = AxisCollection({
        "imm": Axis(
            name="imm",
            kind="ordinal",
            size=2,
            labels=("x0", "x1"),
        ),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [
                {
                    "name": "imm",
                    "type": "ordinal",
                    "coords": ["x0", "x1"],
                }
            ],
            "state": ["X[imm]"],
            "equations": {"X[imm]": "0 * X[imm]"},
            "initial_state": {
                "X[imm]": {"shaped": "x_init", "axes": ["imm"]},
            },
            "operators": [
                {
                    "kind": "jump_integral",
                    "axis": "imm",
                    "rate": "nu",
                    "direction": "up",
                    "kernel": {
                        "form": "matrix",
                        "params": {"matrix": "J"},
                        "param_axes": {"J": ["imm", "imm"]},
                    },
                }
            ],
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.IMEX_EULER),
    )
    times = np.asarray([0.0, 0.2], dtype=np.float64)
    scalar_shape = ResolvedShape()
    kernel_shape = axes.resolve_shape(("imm", "imm"))
    state_shape = axes.resolve_shape(("imm",))
    kernel_template = jnp.asarray([[0.0, 1.0], [0.0, 0.0]], dtype=jnp.float32)
    initial = jnp.asarray([1.0, 0.0], dtype=jnp.float32)

    def final_target(rate: object, kernel_scale: object) -> object:
        result = engine.run(
            system,
            times,
            {},
            {
                "nu": ParameterValue(rate, scalar_shape),
                "J": ParameterValue(kernel_template * kernel_scale, kernel_shape),
                "x_init": ParameterValue(initial, state_shape),
            },
            model_state=system.model_state(axes),
        )
        assert result.__array_namespace__() is jnp
        return result[-1, 2]

    rate = jnp.asarray(0.5, dtype=jnp.float32)
    kernel_scale = jnp.asarray(1.2, dtype=jnp.float32)
    value, gradients = jax.jit(jax.value_and_grad(final_target, argnums=(0, 1)))(
        rate, kernel_scale
    )
    decay = 1.0 + 0.1 * float(rate) * float(kernel_scale)
    expected_value = 1.0 - decay**-2
    expected_rate_derivative = 0.2 * float(kernel_scale) * decay**-3
    expected_kernel_derivative = 0.2 * float(rate) * decay**-3

    assert value == pytest.approx(expected_value, rel=2e-5)
    assert gradients[0] == pytest.approx(expected_rate_derivative, rel=2e-5)
    assert gradients[1] == pytest.approx(expected_kernel_derivative, rel=2e-5)


def test_advection_parameter_is_jittable_and_differentiable() -> None:
    """Typed advection retains a dynamic velocity through the real JAX path."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    axes = AxisCollection({
        "imm": Axis(
            name="imm",
            kind="ordinal",
            size=3,
            labels=("x0", "x1", "x2"),
        ),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [
                {
                    "name": "imm",
                    "type": "ordinal",
                    "coords": ["x0", "x1", "x2"],
                }
            ],
            "state": ["X[imm]"],
            "equations": {"X[imm]": "0 * X[imm]"},
            "initial_state": {
                "X[imm]": {"shaped": "x_init", "axes": ["imm"]},
            },
            "operators": [
                {
                    "kind": "advection",
                    "axis": "imm",
                    "velocity": "speed",
                    "direction": "decreasing",
                    "bc": "periodic",
                }
            ],
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.IMEX_EULER),
    )
    times = np.asarray([0.0, 0.2], dtype=np.float64)
    scalar_shape = ResolvedShape()
    state_shape = axes.resolve_shape(("imm",))
    initial = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float32)

    def final_target(speed: object) -> object:
        result = engine.run(
            system,
            times,
            {},
            {
                "speed": ParameterValue(speed, scalar_shape),
                "x_init": ParameterValue(initial, state_shape),
            },
            model_state=system.model_state(axes),
        )
        assert result.__array_namespace__() is jnp
        return result[-1, 2]

    speed = jnp.asarray(0.5, dtype=jnp.float32)
    value, derivative = jax.jit(jax.value_and_grad(final_target))(speed)

    def expected_target(speed_value: float) -> float:
        operator = np.asarray(
            build_advection_matrix(3, 1.0, -speed_value, bc="periodic")
        )
        half_step_left = np.eye(3) - 0.1 * operator
        expected = np.linalg.solve(half_step_left, np.asarray(initial))
        expected = np.linalg.solve(half_step_left, expected)
        return float(expected[1])

    epsilon = 1e-5
    expected_value = expected_target(float(speed))
    expected_derivative = (
        expected_target(float(speed) + epsilon)
        - expected_target(float(speed) - epsilon)
    ) / (2.0 * epsilon)

    assert value == pytest.approx(expected_value, rel=2e-6)
    assert derivative == pytest.approx(expected_derivative, rel=2e-4)


def test_diffusion_parameter_is_jittable_and_differentiable() -> None:  # noqa: PLR0914
    """Typed diffusion retains a dynamic coefficient through the real JAX path."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    axes = AxisCollection({
        "imm": Axis(
            name="imm",
            kind="ordinal",
            size=3,
            labels=("x0", "x1", "x2"),
        ),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [
                {
                    "name": "imm",
                    "type": "ordinal",
                    "coords": ["x0", "x1", "x2"],
                }
            ],
            "state": ["X[imm]"],
            "equations": {"X[imm]": "0 * X[imm]"},
            "initial_state": {
                "X[imm]": {"shaped": "x_init", "axes": ["imm"]},
            },
            "operators": [
                {
                    "kind": "diffusion",
                    "axis": "imm",
                    "rate": "diffusivity",
                    "bc": "neumann",
                }
            ],
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.IMEX_EULER),
    )
    times = np.asarray([0.0, 0.2], dtype=np.float64)
    scalar_shape = ResolvedShape()
    state_shape = axes.resolve_shape(("imm",))
    initial = jnp.asarray([1.0, 0.0, 0.0], dtype=jnp.float32)

    def solve(coefficient: object) -> object:
        result = engine.run(
            system,
            times,
            {},
            {
                "diffusivity": ParameterValue(coefficient, scalar_shape),
                "x_init": ParameterValue(initial, state_shape),
            },
            model_state=system.model_state(axes),
        )
        assert result.__array_namespace__() is jnp
        return result

    def final_target(coefficient: object) -> object:
        return solve(coefficient)[-1, 2]  # type: ignore[index]

    coefficient = jnp.asarray(0.3, dtype=jnp.float32)
    value, derivative = jax.jit(jax.value_and_grad(final_target))(coefficient)

    def expected_target(coefficient_value: float) -> float:
        operator = np.asarray(
            build_diffusion_matrix(3, 1.0, coefficient_value, bc="neumann")
        )
        half_step_left = np.eye(3) - 0.1 * operator
        expected = np.linalg.solve(half_step_left, np.asarray(initial))
        expected = np.linalg.solve(half_step_left, expected)
        return float(expected[1])

    epsilon = 1e-5
    expected_value = expected_target(float(coefficient))
    expected_derivative = (
        expected_target(float(coefficient) + epsilon)
        - expected_target(float(coefficient) - epsilon)
    ) / (2.0 * epsilon)
    result = solve(coefficient)

    assert value == pytest.approx(expected_value, rel=2e-6)
    assert derivative == pytest.approx(expected_derivative, rel=2e-4)
    assert jnp.sum(result[-1, 1:]) == pytest.approx(1.0, rel=2e-6)  # type: ignore[index]


def test_real_op_system_is_jittable_and_differentiable_through_provider() -> None:  # noqa: PLR0914
    """Portable Heun retains JAX state and parameter gradients end to end."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "state": ["X"],
            "equations": {"X": "rate * X"},
            "initial_state": {"X": 0.0},
        }
    )
    engine = _engine()
    times = np.asarray([0.0, 0.25, 1.0], dtype=np.float64)
    scalar_shape = ResolvedShape()

    def solve(rate: object, initial: object) -> object:
        result = engine.run(
            system,
            times,
            {"X": ParameterValue(initial, scalar_shape)},
            {"rate": ParameterValue(rate, scalar_shape)},
        )
        return result[-1, 1]

    rate = jnp.asarray(-0.3, dtype=jnp.float32)
    initial = jnp.asarray(1.2, dtype=jnp.float32)
    value, gradients = jax.jit(jax.value_and_grad(solve, argnums=(0, 1)))(
        rate,
        initial,
    )

    steps = (0.25, 0.75)
    factors = tuple(1.0 - 0.3 * dt + 0.5 * (-0.3 * dt) ** 2 for dt in steps)
    factor_derivatives = tuple(dt - 0.3 * dt**2 for dt in steps)
    expected_value = 1.2 * factors[0] * factors[1]
    expected_rate_grad = 1.2 * (
        factor_derivatives[0] * factors[1] + factors[0] * factor_derivatives[1]
    )
    expected_initial_grad = factors[0] * factors[1]

    assert value == pytest.approx(expected_value, rel=2e-6)
    assert gradients[0] == pytest.approx(expected_rate_grad, rel=2e-6)
    assert gradients[1] == pytest.approx(expected_initial_grad, rel=2e-6)

    result = engine.run(
        system,
        times,
        {"X": ParameterValue(initial, scalar_shape)},
        {"rate": ParameterValue(rate, scalar_shape)},
    )
    assert result.__array_namespace__() is jnp


def test_state_namespace_controls_mixed_parameter_inputs() -> None:
    """A declared JAX state seed controls mixed parameter evaluation."""
    jnp = pytest.importorskip("jax.numpy")
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "state": ["X"],
            "equations": {"X": "rate * X"},
            "initial_state": {"X": "x0"},
        }
    )
    scalar_shape = ResolvedShape()

    result = _engine().run(
        system,
        np.asarray([0.0, 1.0], dtype=np.float64),
        {},
        {
            "rate": ParameterValue(np.asarray(-0.3), scalar_shape),
            "x0": ParameterValue(jnp.asarray(1.0), scalar_shape),
        },
    )

    assert result.__array_namespace__() is jnp
    assert float(result[-1, 1]) == pytest.approx(0.745, rel=2e-6)


class _UnitPoissonSampler:
    """Deterministic backend-preserving sampler for provider wiring tests."""

    def __init__(self) -> None:
        self.indices: list[int] = []

    def __call__(self, mean: Array, step_index: int, /) -> Array:
        """Return one firing per channel and record the functional index."""
        self.indices.append(step_index)
        xp = mean.__array_namespace__()
        return xp.ones_like(mean)


class _ExcessivePoissonSampler:
    """Force a visible negative-population proposal."""

    def __call__(self, mean: Array, step_index: int, /) -> Array:
        """Return an impossible firing count in the input namespace."""
        del step_index
        xp = mean.__array_namespace__()
        return xp.full_like(mean, 100)


class _ConstantSSASampler:
    """Backend-preserving exact-event sampler with a fixed waiting time."""

    def __init__(self, waiting_time: float) -> None:
        self.waiting_time = waiting_time
        self.indices: list[int] = []

    def __call__(
        self,
        total_rate: Array,
        probabilities: Array,
        draw_index: int,
        /,
    ) -> SSASample:
        """Choose the only channel after a fixed positive delay.

        Returns:
            Exact waiting-time and categorical sample.
        """
        del total_rate
        self.indices.append(draw_index)
        xp = probabilities.__array_namespace__()
        return SSASample(
            xp.asarray(self.waiting_time, dtype=probabilities.dtype),
            xp.asarray(0, dtype=xp.int64),
        )


def _single_reaction_system(
    *, complete_reactants: bool = False, rate: str = "beta"
) -> OpSystemSystem:
    """Build a one-cell transition system for stochastic integration tests.

    Returns:
        Compiled flepimop2 op_system provider.
    """
    transition: dict[str, object] = {
        "name": "infect",
        "from": "S[group]",
        "to": "I[group]",
        "rate": rate,
    }
    if complete_reactants:
        transition["reactants"] = [{"state": "S[group]", "order": 1}]
    return OpSystemSystem(
        spec={
            "kind": "transitions",
            "axes": [{"name": "group", "coords": ["g0"]}],
            "state": ["S[group]", "I[group]"],
            "transitions": [transition],
        }
    )


def _named_initial_state(
    system: OpSystemSystem,
    values: tuple[object, ...],
) -> dict[str, ParameterValue]:
    """Build scalar initial values in the system's expanded semantic order.

    Returns:
        Initial state keyed by expanded state names.
    """
    names = system.option("state_names", None)
    assert isinstance(names, tuple | list)
    return {
        str(name): ParameterValue(value, ResolvedShape())
        for name, value in zip(names, values, strict=True)
    }


def _stochastic_engine(
    *,
    seed: int | None = None,
    max_step: float | None = None,
) -> OpEngineFlepimop2Engine:
    """Build a pure fixed-tau provider.

    Returns:
        Configured op_engine provider.
    """
    return OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.STOCHASTIC,
            stochastic_method=StochasticMethod.TAU_LEAPING,
            random_seed=seed,
            tau_max_step=max_step,
        ),
    )


def test_same_stochastic_network_runs_with_numpy_and_eager_jax() -> None:
    """Injected samplers preserve each backend on the same typed network."""
    jnp = pytest.importorskip("jax.numpy")
    system = _single_reaction_system()
    times = np.asarray([0.0, 1.0], dtype=np.float64)
    params = {"beta": _scalar(1.0)}

    numpy_sampler = _UnitPoissonSampler()
    numpy_result = _stochastic_engine().run(
        system,
        times,
        _named_initial_state(
            system,
            (np.asarray(2.0), np.asarray(0.0)),
        ),
        params,
        poisson_sampler=numpy_sampler,
    )
    jax_sampler = _UnitPoissonSampler()
    jax_result = _stochastic_engine().run(
        system,
        times,
        _named_initial_state(
            system,
            (jnp.asarray(2.0), jnp.asarray(0.0)),
        ),
        params,
        poisson_sampler=jax_sampler,
    )

    expected = np.asarray([[0.0, 2.0, 0.0], [1.0, 1.0, 1.0]])
    np.testing.assert_array_equal(numpy_result, expected)
    np.testing.assert_array_equal(np.asarray(jax_result), expected)
    assert jax_result.__array_namespace__() is jnp
    assert numpy_sampler.indices == [0]
    assert jax_sampler.indices == [0]


def test_seeded_numpy_stochastic_runs_are_reproducible() -> None:
    """The provider derives the same NumPy random stream from the same seed."""
    system = _single_reaction_system()
    times = np.linspace(0.0, 1.0, 11)
    initial = _named_initial_state(
        system,
        (np.asarray(100.0), np.asarray(0.0)),
    )
    params = {"beta": _scalar(0.05)}

    first = _stochastic_engine(seed=90210, max_step=0.1).run(
        system,
        times,
        initial,
        params,
    )
    second = _stochastic_engine(seed=90210, max_step=0.1).run(
        system,
        times,
        initial,
        params,
    )

    np.testing.assert_array_equal(first, second)


def test_direct_ssa_retains_an_event_across_an_output_boundary() -> None:
    """Provider dispatch preserves exact SSA's pending-event semantics."""
    system = _single_reaction_system()
    sampler = _ConstantSSASampler(0.25)
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.STOCHASTIC,
            stochastic_method=StochasticMethod.DIRECT_SSA,
        ),
    )

    result = engine.run(
        system,
        np.asarray([0.0, 0.2, 1.0]),
        _named_initial_state(
            system,
            (np.asarray(2.0), np.asarray(0.0)),
        ),
        {"beta": _scalar(1.0)},
        ssa_sampler=sampler,
    )

    np.testing.assert_array_equal(
        result,
        np.asarray([[0.0, 2.0, 0.0], [0.2, 2.0, 0.0], [1.0, 0.0, 2.0]]),
    )
    assert sampler.indices == [0, 1]


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    "method", [StochasticMethod.DIRECT_SSA, StochasticMethod.ADAPTIVE_TAU_LEAPING]
)
def test_provider_exact_paths_resume_a_piecewise_forced_reaction(
    backend: str,
    method: StochasticMethod,
) -> None:
    """The provider forwards forcing times and keeps typed callbacks native."""
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")
    system = _single_reaction_system(complete_reactants=True)
    reaction = cast("tuple[CompiledReaction, ...]", system.option("reactions"))[0]

    def forced_propensity(t: object, y: StateDict, **params: object) -> object:
        """Gate a compiled reaction with an explicitly piecewise-constant rate.

        Returns:
            The original compiled propensity in the state namespace.
        """
        if cast("float", t) < 0.5:
            params |= {"beta": 0.0}
        return reaction.propensity_fn(t, y, **params)

    system.options["reactions"] = (replace(reaction, propensity_fn=forced_propensity),)
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.STOCHASTIC,
            stochastic_method=method,
            forcing_breakpoints=(0.5,),
        ),
    )
    sampler = _ConstantSSASampler(0.25)
    poisson = _UnitPoissonSampler()
    result = engine.run(
        system,
        np.asarray([0.0, 0.2, 0.5, 0.6, 0.75, 1.0]),
        _named_initial_state(system, (xp.asarray(2.0), xp.asarray(0.0))),
        {"beta": _scalar(1.0)},
        ssa_sampler=sampler,
        poisson_sampler=poisson,
    )

    assert result.__array_namespace__() is xp
    np.testing.assert_array_equal(
        np.asarray(result)[:, 1:],
        [[2, 0], [2, 0], [2, 0], [2, 0], [1, 1], [0, 2]],
    )
    assert sampler.indices == [0, 1]
    assert poisson.indices == []


def _time_table_system(policy: str = "previous") -> OpSystemSystem:
    """Build a real producer with a time-indexed transfer rate.

    Returns:
        Compiled system publishing its interpolation and forcing metadata.
    """
    return OpSystemSystem(
        spec={
            "kind": "transitions",
            "time_axis": "day",
            "time_interpolation": policy,
            "axes": [
                {"name": "group", "coords": ["g0"]},
                {"name": "day", "type": "continuous", "coords": [0.0, 0.5, 0.75]},
            ],
            "state": ["A[group]", "B[group]"],
            "transitions": [
                {
                    "name": "transfer",
                    "from": "A[group]",
                    "to": "B[group]",
                    "rate": "rate[day]",
                    "reactants": [{"state": "A[group]", "order": 1}],
                }
            ],
        }
    )


class _RecordingZeroPoissonSampler:
    """Record backend-native leap means without changing populations."""

    def __init__(self) -> None:
        self.means: list[float] = []
        self.indices: list[int] = []

    def __call__(self, mean: Array, index: int, /) -> Array:
        """Record a draw and preserve its namespace.

        Returns:
            Zero reaction counts.
        """
        self.means.append(float(mean.item()))
        self.indices.append(index)
        xp = mean.__array_namespace__()
        return xp.zeros_like(mean, dtype=xp.int32)


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    "method", [StochasticMethod.DIRECT_SSA, StochasticMethod.ADAPTIVE_TAU_LEAPING]
)
@pytest.mark.parametrize("waiting_time", [0.125, 0.25])
def test_real_hold_producer_resumes_exact_paths_without_engine_schedule(
    backend: str,
    method: StochasticMethod,
    waiting_time: float,
) -> None:
    """Producer declarations wake zero-rate paths and discard boundary ties."""
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")
    system = _time_table_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.STOCHASTIC, stochastic_method=method
        ),
    )
    exact = _ConstantSSASampler(waiting_time)
    poisson = _RecordingZeroPoissonSampler()
    result = engine.run(
        system,
        np.asarray([0.0, 0.2, 0.5, 0.6, 0.75, 1.0]),
        _named_initial_state(system, (xp.asarray(2.0), xp.asarray(0.0))),
        {
            "rate": ParameterValue(
                xp.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
            )
        },
        ssa_sampler=exact,
        poisson_sampler=poisson,
    )
    assert system.option("forcing_breakpoints") == (0.5, 0.75)
    assert engine.validate_system(system) is None
    assert result.__array_namespace__() is xp
    final = [1.0, 1.0] if waiting_time == 0.125 else [2.0, 0.0]
    np.testing.assert_array_equal(
        np.asarray(result)[:, 1:], [[2.0, 0.0]] * 4 + [final] * 2
    )
    assert exact.indices == ([0, 1] if waiting_time == 0.125 else [0])
    assert poisson.indices == []
    assert engine.config.forcing_breakpoints == ()


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    "method", [StochasticMethod.TAU_LEAPING, StochasticMethod.ADAPTIVE_TAU_LEAPING]
)
def test_real_hold_producer_caps_tau_leaps_and_unions_extra_boundaries(
    backend: str,
    method: StochasticMethod,
) -> None:
    """A producer schedule and extra callback boundary share one capped path."""
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")
    system = _time_table_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.STOCHASTIC,
            stochastic_method=method,
            forcing_breakpoints=(0.5, 0.625),
            tau_leap_tolerance=0.9,
            tau_critical_threshold=0,
            tau_exact_fallback_multiplier=0.0,
        ),
    )
    poisson = _RecordingZeroPoissonSampler()
    exact = _ConstantSSASampler(1.0)
    result = engine.run(
        system,
        np.asarray([0.0, 0.25, 1.0]),
        _named_initial_state(system, (xp.asarray(100.0), xp.asarray(0.0))),
        {
            "rate": ParameterValue(
                xp.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
            )
        },
        poisson_sampler=poisson,
        ssa_sampler=exact,
    )
    expected = (
        [0.0, 0.0, 12.5, 12.5, 0.0]
        if method is StochasticMethod.TAU_LEAPING
        else [12.5, 12.5]
    )
    np.testing.assert_allclose(poisson.means, expected)
    assert poisson.indices == list(range(len(expected)))
    assert exact.indices == []
    assert result.__array_namespace__() is xp
    np.testing.assert_array_equal(np.asarray(result)[:, 1:], [[100, 0]] * 3)
    assert engine.config.forcing_breakpoints == (0.5, 0.625)


@pytest.mark.parametrize(
    "points",
    [
        None,
        0.5,
        (True,),
        ("0.5",),
        (np.nan,),
        (np.inf,),
        (0.75, 0.5),
        (0.5, 0.5),
        ((0.5,),),
    ],
)
def test_invalid_producer_forcing_fails_validation_and_run(points: object) -> None:
    """Malformed declarations fail before rates or samplers are evaluated."""
    system = _time_table_system()
    system.options["forcing_breakpoints"] = points
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.STOCHASTIC, stochastic_method=StochasticMethod.DIRECT_SSA
        ),
    )
    issues = engine.validate_system(system)
    assert issues is not None
    assert [issue.kind for issue in issues] == ["invalid_forcing"]
    exact = _ConstantSSASampler(0.25)
    with pytest.raises(ValueError, match="Invalid system"):
        engine.run(
            system,
            np.asarray([0.0, 1.0]),
            _named_initial_state(system, (np.asarray(2.0), np.asarray(0.0))),
            {
                "rate": ParameterValue(
                    np.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
                )
            },
            ssa_sampler=exact,
        )
    assert exact.indices == []


@pytest.mark.parametrize(
    "method",
    [
        method
        for method in StochasticMethod
        if method
        not in {
            StochasticMethod.THINNING_SSA,
            StochasticMethod.REPLICATE_DIRECT_SSA,
            StochasticMethod.TAU_LEAPING,
        }
    ],
)
def test_hybrid_rejects_declared_producer_forcing(method: StochasticMethod) -> None:
    """Unsupported splitting cannot silently drop a producer's forcing changes."""
    system = _time_table_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            stochastic_method=method,
            stochastic_reactions=("transfer",),
        ),
    )
    issues = engine.validate_system(system)
    assert issues is not None
    assert [issue.kind for issue in issues] == ["invalid_forcing"]
    with pytest.raises(ValueError, match="forcing_breakpoints require"):
        engine.run(
            system,
            np.asarray([0.0, 1.0]),
            _named_initial_state(system, (np.asarray(2.0), np.asarray(0.0))),
            {
                "rate": ParameterValue(
                    np.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
                )
            },
        )


def test_hybrid_rejects_producer_forcing_with_adaptive_residual() -> None:
    """Adaptive residual forcing is rejected before stochastic sampling."""
    system = _time_table_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            stochastic_reactions=("transfer",),
            adaptive=True,
        ),
    )
    issues = engine.validate_system(system)
    assert issues is not None
    assert [issue.kind for issue in issues] == ["invalid_forcing"]

    sampler = _RecordingZeroPoissonSampler()
    with pytest.raises(ValueError, match="forcing_breakpoints require"):
        engine.run(
            system,
            np.asarray([0.0, 1.0]),
            _named_initial_state(system, (np.asarray(2.0), np.asarray(0.0))),
            {
                "rate": ParameterValue(
                    np.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
                )
            },
            poisson_sampler=sampler,
        )
    assert sampler.indices == []


@pytest.mark.parametrize("order", ["drift-first", "jump-first"])
@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_hybrid_splits_at_producer_forcing_boundaries(order: str, backend: str) -> None:
    """Forcing changes divide jump phases without adding output observations."""
    system = _time_table_system()
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            method=SolverMethod.EULER,
            stochastic_reactions=("transfer",),
            hybrid_split_order=order,  # type: ignore[arg-type]
            forcing_breakpoints=(0.625,),
        ),
    )
    sampler = _RecordingZeroPoissonSampler()
    result = engine.run(
        system,
        np.asarray([0.0, 1.0]),
        _named_initial_state(system, (xp.asarray(2.0), xp.asarray(0.0))),
        {
            "rate": ParameterValue(
                xp.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
            )
        },
        poisson_sampler=sampler,
    )
    assert engine.validate_system(system) is None
    np.testing.assert_allclose(sampler.means, [0.0, 0.25, 0.25, 0.0])
    assert sampler.indices == [0, 1, 2, 3]
    np.testing.assert_array_equal(np.asarray(result)[:, 1:], [[2.0, 0.0], [2.0, 0.0]])
    assert engine.config.forcing_breakpoints == (0.625,)


@pytest.mark.parametrize("order", ["drift-first", "jump-first"])
def test_hybrid_forcing_uses_one_sided_residual_stages(order: str) -> None:
    """The residual's endpoint stages stay on the incoming forcing side."""
    system = OpSystemSystem(
        spec={
            "kind": "transitions",
            "time_axis": "day",
            "time_interpolation": "previous",
            "axes": [
                {"name": "group", "coords": ["g0"]},
                {"name": "day", "type": "continuous", "coords": [0.0, 0.5, 0.75]},
            ],
            "state": ["A[group]", "B[group]", "C[group]"],
            "transitions": [
                {
                    "name": "transfer",
                    "from": "A[group]",
                    "to": "B[group]",
                    "rate": "rate[day]",
                },
                {"name": "seed", "to": "C[group]", "rate": "0.0"},
            ],
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            method=SolverMethod.HEUN,
            stochastic_reactions=("seed",),
            hybrid_split_order=order,  # type: ignore[arg-type]
        ),
    )
    sampler = _RecordingZeroPoissonSampler()
    result = engine.run(
        system,
        np.asarray([0.0, 1.0]),
        _named_initial_state(
            system, (np.asarray(1.0), np.asarray(0.0), np.asarray(0.0))
        ),
        {
            "rate": ParameterValue(
                np.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
            )
        },
        poisson_sampler=sampler,
    )
    np.testing.assert_allclose(np.asarray(result)[-1, 1:], [0.78125, 0.21875, 0.0])


def test_hybrid_forcing_preserves_output_interval_step_limit() -> None:
    """A forcing split cannot reset the caller's per-output leap budget."""
    system = _time_table_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            stochastic_reactions=("transfer",),
            stochastic_max_steps=2,
        ),
    )
    sampler = _RecordingZeroPoissonSampler()
    with pytest.raises(RuntimeError, match="max_steps"):
        engine.run(
            system,
            np.asarray([0.0, 1.0]),
            _named_initial_state(system, (np.asarray(2.0), np.asarray(0.0))),
            {
                "rate": ParameterValue(
                    np.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
                )
            },
            poisson_sampler=sampler,
        )
    assert sampler.indices == [0, 1]


@pytest.mark.parametrize("order", ["drift-first", "jump-first"])
def test_hybrid_float32_forcing_uses_native_boundaries(order: str) -> None:
    """A rounded forcing coordinate must not create an extra tiny leap."""
    jnp = pytest.importorskip("jax.numpy")
    system = _single_reaction_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            stochastic_reactions=("infect",),
            hybrid_split_order=order,
            forcing_breakpoints=(0.7,),  # type: ignore[arg-type]
            stochastic_max_steps=2,
        ),
    )
    sampler = _RecordingZeroPoissonSampler()
    result = engine.run(
        system,
        np.asarray([0.0, 1.0]),
        _named_initial_state(system, (jnp.asarray(10.0), jnp.asarray(0.0))),
        {"beta": _scalar(0.1)},
        poisson_sampler=sampler,
    )
    assert sampler.indices == [0, 1]
    np.testing.assert_allclose(sampler.means, [0.7, 0.3], rtol=1e-6)
    np.testing.assert_allclose(np.asarray(result)[:, 1:], [[10.0, 0.0], [10.0, 0.0]])


def test_hybrid_float32_rejects_collapsed_forcing_segments() -> None:
    """A breakpoint and output time collapsing in state precision fail early."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is None:
        enable_x64 = jax.experimental.enable_x64
    with enable_x64(new_val=False):
        system = _single_reaction_system()
        engine = OpEngineFlepimop2Engine(
            state_change=StateChangeEnum.FLOW,
            config=OpEngineEngineConfig(
                mode=ExecutionMode.HYBRID,
                stochastic_reactions=("infect",),
                forcing_breakpoints=(0.7,),
            ),
        )
        sampler = _RecordingZeroPoissonSampler()
        with pytest.raises(ValueError, match=r"forcing.*distinct|forcing.*collapse"):
            engine.run(
                system,
                np.asarray([0.69999999, 1.0]),
                _named_initial_state(system, (jnp.asarray(10.0), jnp.asarray(0.0))),
                {"beta": _scalar(0.1)},
                poisson_sampler=sampler,
            )
        assert sampler.indices == []


def test_hybrid_float32_rejects_adjacent_forcing_coordinates() -> None:
    """Adjacent coordinates leave no representable one-sided stage time."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    enable_x64 = getattr(jax, "enable_x64", None)
    if enable_x64 is None:
        enable_x64 = jax.experimental.enable_x64
    with enable_x64(new_val=False):
        first = np.float32(0.7)
        second = np.nextafter(first, np.float32(np.inf))
        system = _single_reaction_system()
        engine = OpEngineFlepimop2Engine(
            state_change=StateChangeEnum.FLOW,
            config=OpEngineEngineConfig(
                mode=ExecutionMode.HYBRID,
                stochastic_reactions=("infect",),
                forcing_breakpoints=(float(first), float(second)),
            ),
        )
        sampler = _RecordingZeroPoissonSampler()
        with pytest.raises(ValueError, match=r"forcing.*representable"):
            engine.run(
                system,
                np.asarray([0.0, 1.0]),
                _named_initial_state(system, (jnp.asarray(10.0), jnp.asarray(0.0))),
                {"beta": _scalar(0.1)},
                poisson_sampler=sampler,
            )
        assert sampler.indices == []


@pytest.mark.parametrize("order", ["drift-first", "jump-first"])
def test_hybrid_float32_forcing_uses_outgoing_jump_rate(order: str) -> None:
    """A rounded-down breakpoint evaluates the new rate after the jump."""
    jnp = pytest.importorskip("jax.numpy")
    system = OpSystemSystem(
        spec={
            "kind": "transitions",
            "time_axis": "day",
            "time_interpolation": "previous",
            "axes": [
                {"name": "group", "coords": ["g0"]},
                {"name": "day", "type": "continuous", "coords": [0.0, 0.7]},
            ],
            "state": ["A[group]", "B[group]"],
            "transitions": [
                {
                    "name": "transfer",
                    "from": "A[group]",
                    "to": "B[group]",
                    "rate": "rate[day]",
                }
            ],
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            stochastic_reactions=("transfer",),
            hybrid_split_order=order,
            stochastic_max_steps=2,  # type: ignore[arg-type]
        ),
    )
    sampler = _RecordingZeroPoissonSampler()
    engine.run(
        system,
        np.asarray([0.0, 1.0]),
        _named_initial_state(system, (jnp.asarray(2.0), jnp.asarray(0.0))),
        {
            "rate": ParameterValue(
                jnp.asarray([0.0, 1.0]), ResolvedShape(("day",), (2,))
            )
        },
        poisson_sampler=sampler,
    )
    assert sampler.indices == [0, 1]
    np.testing.assert_allclose(sampler.means, [0.0, 0.6], rtol=1e-6)


def test_hybrid_float32_substeps_stay_on_outgoing_side() -> None:
    """Substeps near a rounded boundary do not return to the old regime."""
    jnp = pytest.importorskip("jax.numpy")
    system = OpSystemSystem(
        spec={
            "kind": "transitions",
            "time_axis": "day",
            "time_interpolation": "previous",
            "axes": [
                {"name": "group", "coords": ["g0"]},
                {
                    "name": "day",
                    "type": "continuous",
                    "coords": [999999.8, 1000000.02, 1000000.2],
                },
            ],
            "state": ["A[group]", "B[group]"],
            "transitions": [
                {
                    "name": "transfer",
                    "from": "A[group]",
                    "to": "B[group]",
                    "rate": "rate[day]",
                }
            ],
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            stochastic_reactions=("transfer",),
            tau_max_step=0.01,
        ),
    )
    sampler = _RecordingZeroPoissonSampler()
    engine.run(
        system,
        np.asarray([999999.8, 1000000.2]),
        _named_initial_state(system, (jnp.asarray(2.0), jnp.asarray(0.0))),
        {
            "rate": ParameterValue(
                jnp.asarray([0.0, 1.0, 1.0]), ResolvedShape(("day",), (3,))
            )
        },
        poisson_sampler=sampler,
    )
    first_positive = next(
        index for index, value in enumerate(sampler.means) if value > 0
    )
    assert all(value > 0 for value in sampler.means[first_positive:])


def test_hybrid_float32_substeps_keep_callback_on_outgoing_side() -> None:
    """Python-time callbacks remain on the selected side of a rounded jump."""
    jnp = pytest.importorskip("jax.numpy")

    class Network:
        """Minimal source-only network with a Python-time forcing callback."""

        n_state = 1
        n_channels = 1
        stoichiometry = np.asarray([[1]])

        @staticmethod
        def propensity(time: float, state: Array) -> Array:
            """Return the active step's source rate."""
            return cast("Array", jnp.full_like(state, float(time >= 1000000.02)))

        def mean_drift(self, time: float, state: Array) -> Array:
            """Return the selected reaction's mean drift."""
            return self.propensity(time, state)

    network = Network()
    config = OpEngineEngineConfig(
        mode=ExecutionMode.HYBRID,
        stochastic_reactions=("seed",),
        forcing_breakpoints=(1000000.02,),
        tau_max_step=0.01,
    )
    sampler = _RecordingZeroPoissonSampler()
    provider._run_hybrid(  # noqa: SLF001
        np.asarray([999999.8, 1000000.2]),
        jnp.asarray([0.0]),
        network=network,
        config=config,
        kwargs={"poisson_sampler": sampler},  # type: ignore[arg-type]
        rhs=network.mean_drift,
        run_config=config.to_run_config(),
        operators=None,
        operator_axis="state",
    )
    first_positive = next(
        index for index, value in enumerate(sampler.means) if value > 0
    )
    assert all(value > 0 for value in sampler.means[first_positive:])


def test_hybrid_forcing_resets_step_limit_at_output_boundaries() -> None:
    """The aggregate leap budget resets only at requested output times."""
    system = _time_table_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            stochastic_reactions=("transfer",),
            stochastic_max_steps=2,
        ),
    )
    sampler = _RecordingZeroPoissonSampler()
    engine.run(
        system,
        np.asarray([0.0, 0.5, 1.0]),
        _named_initial_state(system, (np.asarray(2.0), np.asarray(0.0))),
        {
            "rate": ParameterValue(
                np.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
            )
        },
        poisson_sampler=sampler,
    )
    assert sampler.indices == [0, 1, 2]


def test_deterministic_execution_uses_the_real_hold_producer() -> None:
    """Producer metadata remains compatible with ordinary deterministic steps."""
    system = _time_table_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(method=SolverMethod.EULER, fixed_max_step=0.125),
    )
    assert engine.validate_system(system) is None
    result = engine.run(
        system,
        np.asarray([0.0, 0.5, 0.75, 1.0]),
        _named_initial_state(system, (np.asarray(2.0), np.asarray(0.0))),
        {
            "rate": ParameterValue(
                np.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
            )
        },
    )
    np.testing.assert_allclose(
        np.asarray(result)[:, 1:], [[2.0, 0.0]] * 2 + [[1.53125, 0.46875]] * 2
    )


def test_linear_table_coordinates_do_not_create_tau_boundaries() -> None:
    """A smooth producer retains the existing left-endpoint leap approximation."""
    system = _time_table_system("linear")
    assert system.option("time_coordinates") == (0.0, 0.5, 0.75)
    assert system.option("forcing_breakpoints") == ()
    poisson = _RecordingZeroPoissonSampler()
    _stochastic_engine().run(
        system,
        np.asarray([0.0, 1.0]),
        _named_initial_state(system, (np.asarray(100.0), np.asarray(0.0))),
        {
            "rate": ParameterValue(
                np.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
            )
        },
        poisson_sampler=poisson,
    )
    assert poisson.means == [0.0]
    assert poisson.indices == [0]


def test_producer_schedule_is_run_local_and_optional_for_legacy_systems() -> None:
    """Reusing an engine with an older producer cannot retain forcing times."""
    engine = _stochastic_engine()
    forced = _time_table_system()
    first = _RecordingZeroPoissonSampler()
    engine.run(
        forced,
        np.asarray([0.0, 1.0]),
        _named_initial_state(forced, (np.asarray(100.0), np.asarray(0.0))),
        {
            "rate": ParameterValue(
                np.asarray([0.0, 1.0, 0.0]), ResolvedShape(("day",), (3,))
            )
        },
        poisson_sampler=first,
    )
    assert first.means == [0.0, 25.0, 0.0]
    legacy = _single_reaction_system()
    legacy.options.pop("forcing_breakpoints")
    second = _RecordingZeroPoissonSampler()
    engine.run(
        legacy,
        np.asarray([0.0, 1.0]),
        _named_initial_state(legacy, (np.asarray(100.0), np.asarray(0.0))),
        {"beta": _scalar(0.1)},
        poisson_sampler=second,
    )
    assert second.means == [10.0]
    assert second.indices == [0]
    assert engine.config.forcing_breakpoints == ()


@pytest.mark.parametrize("backend", ["numpy", "jax"])
@pytest.mark.parametrize(
    "method", [StochasticMethod.TAU_LEAPING, StochasticMethod.ADAPTIVE_TAU_LEAPING]
)
def test_provider_tau_leaps_cap_a_piecewise_forced_reaction(
    backend: str,
    method: StochasticMethod,
) -> None:
    """Both tau methods receive forcing caps and retain backend-native arrays."""
    xp = np if backend == "numpy" else pytest.importorskip("jax.numpy")
    system = _single_reaction_system(complete_reactants=True)
    reaction = cast("tuple[CompiledReaction, ...]", system.option("reactions"))[0]
    evaluated: list[float] = []
    means: list[float] = []
    indices: list[int] = []

    def forced_propensity(t: object, y: StateDict, **params: object) -> object:
        """Gate the compiled callback and record its evaluation times.

        Returns:
            Backend-native reaction rates.
        """
        time = cast("float", t)
        evaluated.append(time)
        params |= {"beta": 1.0 if 0.25 <= time < 0.75 else 0.0}
        return reaction.propensity_fn(t, y, **params)

    def poisson_sampler(mean: Array, index: int, /) -> Array:
        """Record native means without consuming any population.

        Returns:
            Zero integer reaction counts.
        """
        assert mean.__array_namespace__() is xp
        means.append(float(mean.item()))
        indices.append(index)
        return xp.zeros_like(mean, dtype=xp.int32)

    system.options["reactions"] = (replace(reaction, propensity_fn=forced_propensity),)
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.STOCHASTIC,
            stochastic_method=method,
            forcing_breakpoints=(0.25, 0.75),
            tau_leap_tolerance=0.9,
            tau_critical_threshold=0,
            tau_exact_fallback_multiplier=0.0,
        ),
    )
    exact = _ConstantSSASampler(1.0)
    result = engine.run(
        system,
        np.asarray([0.0, 0.5, 1.0]),
        _named_initial_state(system, (xp.asarray(100.0), xp.asarray(0.0))),
        {"beta": _scalar(1.0)},
        poisson_sampler=poisson_sampler,
        ssa_sampler=exact,
    )

    assert result.__array_namespace__() is xp
    np.testing.assert_array_equal(np.asarray(result)[:, 1:], [[100, 0]] * 3)
    assert evaluated == [0.0, 0.25, 0.5, 0.75]
    expected_means = (
        [0.0, 25.0, 25.0, 0.0]
        if method is StochasticMethod.TAU_LEAPING
        else [25.0, 25.0]
    )
    np.testing.assert_allclose(means, expected_means)
    assert indices == list(range(len(expected_means)))
    assert exact.indices == []


def test_tau_indices_are_global_across_output_intervals() -> None:
    """Pure stochastic step indices do not restart at output boundaries."""
    system = _single_reaction_system()
    sampler = _UnitPoissonSampler()

    _stochastic_engine(max_step=0.25).run(
        system,
        np.asarray([0.0, 0.5, 1.0]),
        _named_initial_state(
            system,
            (np.asarray(10.0), np.asarray(0.0)),
        ),
        {"beta": _scalar(0.1)},
        poisson_sampler=sampler,
    )

    assert sampler.indices == [0, 1, 2, 3]


def test_negative_tau_proposal_fails_instead_of_clipping() -> None:
    """Provider stochastic runs retain the core's visible non-negativity error."""
    system = _single_reaction_system()

    with pytest.raises(RuntimeError, match="negative population"):
        _stochastic_engine().run(
            system,
            np.asarray([0.0, 1.0]),
            _named_initial_state(
                system,
                (np.asarray(2.0), np.asarray(0.0)),
            ),
            {"beta": _scalar(1.0)},
            poisson_sampler=_ExcessivePoissonSampler(),
        )


def test_adaptive_tau_requires_authoritative_reactant_metadata() -> None:
    """Legacy source inference cannot be mistaken for a complete network.

    The rate reads ``I``, so the synthesized source alone is incomplete.
    """
    system = _single_reaction_system(rate="beta * I[group]")
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.STOCHASTIC,
            stochastic_method=StochasticMethod.ADAPTIVE_TAU_LEAPING,
            tau_critical_threshold=0,
            tau_exact_fallback_multiplier=0.0,
        ),
    )

    with pytest.raises(ValueError, match="complete molecular reactant metadata"):
        engine.run(
            system,
            np.asarray([0.0, 0.1]),
            _named_initial_state(
                system,
                (np.asarray(10.0), np.asarray(0.0)),
            ),
            {"beta": _scalar(0.1)},
            poisson_sampler=_UnitPoissonSampler(),
            ssa_sampler=_ConstantSSASampler(1.0),
        )


def test_adaptive_tau_runs_same_typed_network_with_numpy_and_eager_jax() -> None:
    """Complete metadata drives backend-preserving adaptive provider runs."""
    jnp = pytest.importorskip("jax.numpy")
    system = _single_reaction_system(complete_reactants=True)
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.STOCHASTIC,
            stochastic_method=StochasticMethod.ADAPTIVE_TAU_LEAPING,
            tau_leap_tolerance=0.5,
            tau_critical_threshold=0,
            tau_exact_fallback_multiplier=0.0,
        ),
    )
    times = np.asarray([0.0, 0.1])
    params = {"beta": _scalar(0.1)}

    numpy_result = engine.run(
        system,
        times,
        _named_initial_state(
            system,
            (np.asarray(10.0), np.asarray(0.0)),
        ),
        params,
        poisson_sampler=_UnitPoissonSampler(),
        ssa_sampler=_ConstantSSASampler(1.0),
    )
    jax_result = engine.run(
        system,
        times,
        _named_initial_state(
            system,
            (jnp.asarray(10.0), jnp.asarray(0.0)),
        ),
        params,
        poisson_sampler=_UnitPoissonSampler(),
        ssa_sampler=_ConstantSSASampler(1.0),
    )

    expected = np.asarray([[0.0, 10.0, 0.0], [0.1, 9.0, 1.0]])
    np.testing.assert_array_equal(numpy_result, expected)
    np.testing.assert_allclose(np.asarray(jax_result), expected, rtol=1e-7, atol=0.0)
    assert jax_result.__array_namespace__() is jnp


@pytest.mark.parametrize(
    ("order", "expected"),
    [("drift-first", [9.0, 1.5, 0.5]), ("jump-first", [9.0, 1.0, 1.0])],
)
def test_hybrid_selected_channels_jump_and_residual_stays_deterministic(
    order: str, expected: list[float]
) -> None:
    """Hybrid Lie splitting removes selected mean drift before sampling it."""
    system = OpSystemSystem(
        spec={
            "kind": "transitions",
            "axes": [{"name": "group", "coords": ["g0"]}],
            "state": ["S[group]", "I[group]", "R[group]"],
            "transitions": [
                {
                    "name": "infect",
                    "from": "S[group]",
                    "to": "I[group]",
                    "rate": "beta",
                },
                {
                    "name": "recover",
                    "from": "I[group]",
                    "to": "R[group]",
                    "rate": "gamma",
                },
            ],
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            method=SolverMethod.EULER,
            stochastic_method=StochasticMethod.TAU_LEAPING,
            stochastic_reactions=("infect",),
            hybrid_split_order=order,  # type: ignore[arg-type]
        ),
    )
    sampler = _UnitPoissonSampler()

    result = engine.run(
        system,
        np.asarray([0.0, 1.0]),
        _named_initial_state(
            system,
            (np.asarray(10.0), np.asarray(1.0), np.asarray(0.0)),
        ),
        {"beta": _scalar(0.1), "gamma": _scalar(0.5)},
        poisson_sampler=sampler,
    )

    np.testing.assert_allclose(
        result,
        np.asarray([[0.0, 10.0, 1.0, 0.0], [1.0, *expected]]),
        rtol=0.0,
        atol=0.0,
    )
    assert sampler.indices == [0]
    np.testing.assert_allclose(np.asarray(result)[:, 1:].sum(axis=1), 11.0)
    if order == "drift-first":
        deterministic = OpEngineFlepimop2Engine(
            state_change=StateChangeEnum.FLOW,
            config=OpEngineEngineConfig(method=SolverMethod.EULER),
        ).run(
            system,
            np.asarray([0.0, 1.0]),
            _named_initial_state(
                system, (np.asarray(10.0), np.asarray(1.0), np.asarray(0.0))
            ),
            {"beta": _scalar(0.1), "gamma": _scalar(0.5)},
        )
        np.testing.assert_array_equal(result, deterministic)


@pytest.mark.parametrize("order", ["drift-first", "jump-first"])
def test_hybrid_sampler_indices_do_not_restart_between_split_intervals(
    order: str,
) -> None:
    """Hybrid subproblem solvers expose one monotonic sampler index stream."""
    system = _single_reaction_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            method=SolverMethod.EULER,
            stochastic_reactions=("infect",),
            hybrid_split_order=order,  # type: ignore[arg-type]
        ),
    )
    sampler = _UnitPoissonSampler()

    engine.run(
        system,
        np.asarray([0.0, 0.5, 1.0]),
        _named_initial_state(
            system,
            (np.asarray(10.0), np.asarray(0.0)),
        ),
        {"beta": _scalar(0.1)},
        poisson_sampler=sampler,
    )

    assert sampler.indices == [0, 1]


@pytest.mark.parametrize("order", ["drift-first", "jump-first"])
def test_hybrid_direct_ssa_records_firings_without_changing_trajectory(
    order: str,
) -> None:
    """Record actual selected-channel jumps across all hybrid output intervals."""
    system = _single_reaction_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            method=SolverMethod.EULER,
            stochastic_method=StochasticMethod.DIRECT_SSA,
            stochastic_reactions=("infect",),
            random_seed=42,
            hybrid_split_order=order,  # type: ignore[arg-type]
        ),
    )
    times = np.asarray([0.0, 0.5, 1.3, 2.0])
    initial = _named_initial_state(system, (np.asarray(10.0), np.asarray(0.0)))
    params = {"beta": _scalar(0.8)}
    recorder = FiringRecorder()

    recorded = engine.run(system, times, initial, params, firing_recorder=recorder)
    unrecorded = engine.run(system, times, initial, params)

    np.testing.assert_array_equal(recorded, unrecorded)
    np.testing.assert_array_equal(recorder.cumulative[:, 0, 0], recorded[:, 2])
    assert recorder.counts.shape == (len(times) - 1, 1, 1)
    assert recorder.counts.sum() > 0


@pytest.mark.parametrize(
    ("order", "expected"),
    [
        ("drift-first", [[10.0, 1.0, 0.0], [9.0, 1.5, 0.5], [8.0, 1.75, 1.25]]),
        ("jump-first", [[10.0, 1.0, 0.0], [9.0, 1.0, 1.0], [8.0, 1.0, 2.0]]),
    ],
)
def test_hybrid_direct_ssa_order_with_noncommuting_residual(
    order: str, expected: list[list[float]]
) -> None:
    """Record actual jumps and discarded waits across noncommuting split phases."""
    system = OpSystemSystem(
        spec={
            "kind": "transitions",
            "axes": [{"name": "group", "coords": ["g0"]}],
            "state": ["S[group]", "I[group]", "R[group]"],
            "transitions": [
                {
                    "name": "infect",
                    "from": "S[group]",
                    "to": "I[group]",
                    "rate": "beta",
                },
                {
                    "name": "recover",
                    "from": "I[group]",
                    "to": "R[group]",
                    "rate": "gamma",
                },
            ],
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            method=SolverMethod.EULER,
            stochastic_method=StochasticMethod.DIRECT_SSA,
            stochastic_reactions=("infect",),
            hybrid_split_order=order,  # type: ignore[arg-type]
        ),
    )
    sampler = _ConstantSSASampler(0.6)
    recorder = FiringRecorder()
    result = engine.run(
        system,
        np.asarray([0.0, 1.0, 2.0]),
        _named_initial_state(
            system, (np.asarray(10.0), np.asarray(1.0), np.asarray(0.0))
        ),
        {"beta": _scalar(0.1), "gamma": _scalar(0.5)},
        ssa_sampler=sampler,
        firing_recorder=recorder,
    )
    np.testing.assert_allclose(np.asarray(result)[:, 1:], expected)
    np.testing.assert_allclose(np.asarray(result)[:, 1:].sum(axis=1), 11.0)
    np.testing.assert_array_equal(recorder.counts[:, 0, 0], [1, 1])
    np.testing.assert_array_equal(recorder.cumulative[:, 0, 0], [0, 1, 2])
    assert sampler.indices == [0, 1, 2, 3]


def test_hybrid_direct_ssa_records_eager_jax_firings() -> None:
    """Host-side counts preserve the state namespace in eager JAX execution."""
    jnp = pytest.importorskip("jax.numpy")
    system = _single_reaction_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            method=SolverMethod.EULER,
            stochastic_method=StochasticMethod.DIRECT_SSA,
            stochastic_reactions=("infect",),
        ),
    )
    times = np.asarray([0.0, 0.5, 1.0])
    initial = _named_initial_state(system, (jnp.asarray(10.0), jnp.asarray(0.0)))
    recorder = FiringRecorder()
    result = engine.run(
        system,
        times,
        initial,
        {"beta": _scalar(0.8)},
        firing_recorder=recorder,
        ssa_sampler=_ConstantSSASampler(0.25),
    )
    assert result.__array_namespace__() is jnp
    np.testing.assert_array_equal(
        recorder.cumulative[:, 0, 0], np.asarray(result[:, 2])
    )
    np.testing.assert_array_equal(recorder.counts[:, 0, 0], [2, 2])


def test_hybrid_direct_ssa_recorder_selects_channels_and_resets() -> None:
    """Selected cell channels stay aligned and reused recorders start fresh."""
    system = OpSystemSystem(
        spec={
            "kind": "transitions",
            "axes": [{"name": "group", "coords": ["g0", "g1"]}],
            "state": ["S[group]", "I[group]"],
            "transitions": [
                {"name": "infect", "from": "S[group]", "to": "I[group]", "rate": "beta"}
            ],
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            method=SolverMethod.EULER,
            stochastic_method=StochasticMethod.DIRECT_SSA,
            stochastic_reactions=("infect",),
            random_seed=42,
        ),
    )
    initial = _named_initial_state(
        system, (np.asarray(10.0), np.asarray(10.0), np.asarray(0.0), np.asarray(0.0))
    )
    params = {"beta": _scalar(0.8)}
    recorder = FiringRecorder((1,))
    for times in (
        np.asarray([0.0, 0.5, 1.3, 2.0]),
        np.asarray([0.0, 1.0]),
        np.asarray([0.0]),
    ):
        result = engine.run(system, times, initial, params, firing_recorder=recorder)
        assert recorder.channel_indices == (1,)
        assert recorder.counts.shape == (len(times) - 1, 1, 1)
        np.testing.assert_array_equal(recorder.cumulative[:, 0, 0], result[:, 4])
    with pytest.raises(ValueError, match="outside the reaction layout"):
        engine.run(system, times, initial, params, firing_recorder=FiringRecorder((2,)))


def test_hybrid_direct_ssa_records_jumps_not_residual_flow() -> None:
    """Recorded jump counts exclude deterministic recovery and preserve RNG indices."""
    system = OpSystemSystem(
        spec={
            "kind": "transitions",
            "axes": [{"name": "group", "coords": ["g0"]}],
            "state": ["S[group]", "I[group]", "R[group]"],
            "transitions": [
                {
                    "name": "infect",
                    "from": "S[group]",
                    "to": "I[group]",
                    "rate": "beta",
                },
                {
                    "name": "recover",
                    "from": "I[group]",
                    "to": "R[group]",
                    "rate": "gamma",
                },
            ],
        }
    )
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            method=SolverMethod.EULER,
            stochastic_method=StochasticMethod.DIRECT_SSA,
            stochastic_reactions=("infect",),
        ),
    )
    times = np.asarray([0.0, 1.0, 2.0])
    initial = _named_initial_state(
        system, (np.asarray(10.0), np.asarray(2.0), np.asarray(0.0))
    )
    params = {"beta": _scalar(0.5), "gamma": _scalar(0.1)}
    recorder = FiringRecorder()
    recorded_sampler = _ConstantSSASampler(0.25)
    unrecorded_sampler = _ConstantSSASampler(0.25)
    recorded = engine.run(
        system,
        times,
        initial,
        params,
        firing_recorder=recorder,
        ssa_sampler=recorded_sampler,
    )
    unrecorded = engine.run(
        system, times, initial, params, ssa_sampler=unrecorded_sampler
    )
    np.testing.assert_array_equal(recorded, unrecorded)
    np.testing.assert_array_equal(recorder.counts[:, 0, 0], [4, 4])
    np.testing.assert_array_equal(recorder.cumulative[:, 0, 0], 10.0 - recorded[:, 1])
    assert recorded[-1, 3] > 0.0
    assert recorded_sampler.indices == unrecorded_sampler.indices


@pytest.mark.parametrize(
    "method", [StochasticMethod.TAU_LEAPING, StochasticMethod.ADAPTIVE_TAU_LEAPING]
)
@pytest.mark.parametrize("mode", [ExecutionMode.STOCHASTIC, ExecutionMode.HYBRID])
@pytest.mark.parametrize("backend", ["numpy", "jax"])
def test_provider_tau_records_accepted_firings(
    method: StochasticMethod,
    mode: ExecutionMode,
    backend: str,
) -> None:
    """Both modes and leap methods record accepted firings without changing paths."""
    xp = pytest.importorskip("jax.numpy") if backend == "jax" else np
    system = _single_reaction_system(complete_reactants=True)
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=mode,
            method=SolverMethod.EULER,
            stochastic_method=method,
            stochastic_reactions=("infect",) if mode is ExecutionMode.HYBRID else (),
            tau_critical_threshold=0,
            tau_exact_fallback_multiplier=0.0,
        ),
    )
    initial = _named_initial_state(system, (xp.asarray(10.0), xp.asarray(0.0)))
    times = np.asarray([0.0, 0.5, 1.0])
    params = {"beta": _scalar(0.1)}
    recorder = FiringRecorder()
    recorded = engine.run(
        system,
        times,
        initial,
        params,
        firing_recorder=recorder,
        poisson_sampler=_UnitPoissonSampler(),
        ssa_sampler=_ConstantSSASampler(1.0),
    )
    unrecorded = engine.run(
        system,
        times,
        initial,
        params,
        poisson_sampler=_UnitPoissonSampler(),
        ssa_sampler=_ConstantSSASampler(1.0),
    )
    np.testing.assert_array_equal(np.asarray(recorded), np.asarray(unrecorded))
    np.testing.assert_array_equal(recorder.counts[:, 0, 0], [1, 1])
    np.testing.assert_array_equal(
        recorder.cumulative[:, 0, 0], 10.0 - np.asarray(recorded[:, 1])
    )


@pytest.mark.parametrize(
    "method", [StochasticMethod.TAU_LEAPING, StochasticMethod.ADAPTIVE_TAU_LEAPING]
)
@pytest.mark.parametrize("mode", [ExecutionMode.STOCHASTIC, ExecutionMode.HYBRID])
def test_provider_tau_preserves_legacy_core_without_recorder(
    monkeypatch: pytest.MonkeyPatch, method: StochasticMethod, mode: ExecutionMode
) -> None:
    """Existing tau runs do not pass a new keyword to older core solvers."""
    solver_class = (
        provider.TauLeapingSolver
        if method is StochasticMethod.TAU_LEAPING
        else provider.AdaptiveTauLeapingSolver
    )
    original_run = solver_class.run

    def legacy_run(self: object, *args: object, **kwargs: object) -> None:
        assert "recorder" not in kwargs
        original_run(self, *args, **kwargs)

    monkeypatch.setattr(solver_class, "run", legacy_run)
    monkeypatch.delattr(FiringRecorder, "record_counts", raising=False)
    system = _single_reaction_system(complete_reactants=True)
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=mode,
            method=SolverMethod.EULER,
            stochastic_method=method,
            stochastic_reactions=("infect",) if mode is ExecutionMode.HYBRID else (),
            tau_critical_threshold=0,
            tau_exact_fallback_multiplier=0.0,
        ),
    )
    initial = _named_initial_state(system, (np.asarray(10.0), np.asarray(0.0)))
    times = np.asarray([0.0, 0.5])
    params = {"beta": _scalar(0.1)}
    engine.run(
        system,
        times,
        initial,
        params,
        poisson_sampler=_UnitPoissonSampler(),
        ssa_sampler=_ConstantSSASampler(1.0),
    )
    with pytest.raises(
        ValueError, match="requires an op-engine core with bulk firing-count support"
    ):
        engine.run(
            system,
            times,
            initial,
            params,
            firing_recorder=FiringRecorder(),
            poisson_sampler=_UnitPoissonSampler(),
            ssa_sampler=_ConstantSSASampler(1.0),
        )


def test_hybrid_direct_ssa_rejects_invalid_recorder() -> None:
    """Hybrid recording accepts the existing recorder contract only."""
    system = _single_reaction_system()
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            stochastic_method=StochasticMethod.DIRECT_SSA,
            stochastic_reactions=("infect",),
        ),
    )
    initial = _named_initial_state(system, (np.asarray(10.0), np.asarray(0.0)))
    with pytest.raises(TypeError, match="firing_recorder must be a FiringRecorder"):
        engine.run(
            system,
            np.asarray([0.0, 1.0]),
            initial,
            {"beta": _scalar(0.1)},
            firing_recorder=object(),
        )


def test_flat_pytree_and_block_layouts_agree_and_block_is_differentiable() -> (  # noqa: PLR0914
    None
):
    """op_system block metadata drives one vmapped JAX solve without flattening."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    axes = AxisCollection({
        "age": Axis(
            name="age",
            kind="categorical",
            size=2,
            labels=("young", "old"),
        ),
        "loc": Axis(
            name="loc",
            kind="categorical",
            size=3,
            labels=("a", "b", "c"),
        ),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [
                {"name": "age", "coords": ["young", "old"]},
                {"name": "loc", "coords": ["a", "b", "c"]},
            ],
            "state": ["X[age, loc]", "Y[age, loc]"],
            "equations": {
                "X[age, loc]": "rate[loc] * X[age, loc]",
                "Y[age, loc]": "-decay * Y[age, loc]",
            },
            "initial_state": {
                "X[age, loc]": {"shaped": "x0", "axes": ["age", "loc"]},
                "Y[age, loc]": {"shaped": "y0", "axes": ["age", "loc"]},
            },
            "factorize_axes": ["loc"],
        }
    )
    times = np.asarray([0.0, 0.4, 1.0], dtype=np.float64)
    rates = jnp.asarray([-0.1, -0.2, -0.3], dtype=jnp.float32)
    x0 = jnp.asarray([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]], dtype=jnp.float32)
    y0 = jnp.asarray([[4.0, 5.0, 6.0], [4.5, 5.5, 6.5]], dtype=jnp.float32)
    state_shape = axes.resolve_shape(("age", "loc"))
    rate_shape = axes.resolve_shape(("loc",))

    def parameters(rate_values: Array) -> dict[str, ParameterValue]:
        return {
            "x0": ParameterValue(x0, state_shape),
            "y0": ParameterValue(y0, state_shape),
            "rate": ParameterValue(rate_values, rate_shape),
            "decay": ParameterValue(jnp.asarray(0.15), ResolvedShape()),
        }

    def engine(layout: StateLayout) -> OpEngineFlepimop2Engine:
        return OpEngineFlepimop2Engine(
            state_change=StateChangeEnum.FLOW,
            config=OpEngineEngineConfig(
                method=SolverMethod.RK4,
                fixed_max_step=0.125,
                state_layout=layout,
                block_axis="loc" if layout is StateLayout.BLOCK else None,
            ),
        )

    flat_result = engine(StateLayout.FLAT).run(
        system,
        times,
        {},
        parameters(rates),
        model_state=system.model_state(axes),
    )
    pytree_result = engine(StateLayout.PYTREE).run(
        system,
        times,
        {},
        parameters(rates),
        model_state=system.model_state(axes),
    )
    block_engine = engine(StateLayout.BLOCK)
    block_result = block_engine.run(
        system,
        times,
        {},
        parameters(rates),
        model_state=system.model_state(axes),
    )

    np.testing.assert_allclose(pytree_result, flat_result, rtol=2e-6, atol=2e-7)
    np.testing.assert_allclose(block_result, flat_result, rtol=2e-6, atol=2e-7)

    def objective(rate_values: Array) -> Array:
        result = block_engine.run(
            system,
            times,
            {},
            parameters(rate_values),
            model_state=system.model_state(axes),
        )
        return result[-1, 1:].sum()

    value, gradient = jax.jit(jax.value_and_grad(objective))(rates)
    assert bool(jnp.isfinite(value))
    assert gradient.shape == rates.shape
    assert bool(jnp.all(jnp.isfinite(gradient)))
    assert str(jax.make_jaxpr(objective)(rates)).count("scan[") == 1


def test_adaptive_block_layout_discovers_and_replays_one_shared_schedule() -> None:  # noqa: PLR0914
    """Flat conservative discovery drives vmapped block replay and gradients."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    axes = AxisCollection({
        "age": Axis(
            name="age",
            kind="categorical",
            size=2,
            labels=("young", "old"),
        ),
        "loc": Axis(
            name="loc",
            kind="categorical",
            size=3,
            labels=("a", "b", "c"),
        ),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [
                {"name": "age", "coords": ["young", "old"]},
                {"name": "loc", "coords": ["a", "b", "c"]},
            ],
            "state": ["X[age, loc]"],
            "equations": {"X[age, loc]": "rate[loc] * X[age, loc]"},
            "initial_state": {
                "X[age, loc]": {"shaped": "x0", "axes": ["age", "loc"]},
            },
            "factorize_axes": ["loc"],
        }
    )
    times = np.asarray([0.0, 0.25, 0.7, 1.0], dtype=np.float64)
    state_shape = axes.resolve_shape(("age", "loc"))
    rate_shape = axes.resolve_shape(("loc",))
    rates = jnp.asarray([-0.1, -0.3, -0.8], dtype=jnp.float32)
    initial = jnp.asarray([[1.0, 2.0, 3.0], [1.5, 2.5, 3.5]], dtype=jnp.float32)
    engine = OpEngineFlepimop2Engine(
        state_change=StateChangeEnum.FLOW,
        config=OpEngineEngineConfig(
            method=SolverMethod.DOPRI5,
            adaptive=True,
            rtol=1e-6,
            atol=1e-8,
            max_steps=128,
            state_layout=StateLayout.BLOCK,
            block_axis="loc",
        ),
    )

    def params(rate_values: Array) -> dict[str, ParameterValue]:
        return {
            "x0": ParameterValue(initial, state_shape),
            "rate": ParameterValue(rate_values, rate_shape),
        }

    discovered = engine.run_adaptive(
        system,
        times,
        {},
        params(rates),
        model_state=system.model_state(axes),
    )
    replayed = engine.run_adaptive(
        system,
        times,
        {},
        params(rates),
        model_state=system.model_state(axes),
        schedule=discovered.schedule,
    )

    np.testing.assert_allclose(
        replayed.trajectory,
        discovered.trajectory,
        rtol=2e-6,
        atol=2e-7,
    )
    assert discovered.schedule.step_schedule.output_times == tuple(times)
    assert all(discovered.schedule.step_schedule.step_sizes)
    diagnostics = replayed.replay_diagnostics
    assert diagnostics is not None
    assert bool(diagnostics.accurate.item())
    assert diagnostics.max_error_norm.item() <= diagnostics.error_factor.item()
    assert diagnostics.inaccurate_steps.item() == 0
    assert diagnostics.step_count.item() == 3 * sum(
        map(len, discovered.schedule.step_schedule.step_sizes)
    )
    assert replayed.require_accurate() is replayed

    prepared = engine.prepare(
        system,
        times,
        {},
        params(rates),
        model_state=system.model_state(axes),
        adaptive_schedule=discovered.schedule,
    )
    prepared_replay = prepared.run({}, params(rates))
    np.testing.assert_allclose(
        prepared_replay,
        replayed.trajectory,
        rtol=2e-6,
        atol=2e-7,
    )
    assert prepared.adaptive

    def objective(rate_values: Array) -> Array:
        result = prepared(
            {},
            {
                "x0": initial,
                "rate": rate_values,
            },
        )
        return result[-1, 1:].sum()

    value, gradient = jax.jit(jax.value_and_grad(objective))(rates)
    expected = initial * jnp.exp(rates)
    assert value == pytest.approx(float(expected.sum()), rel=3e-5)
    np.testing.assert_allclose(gradient, expected.sum(axis=0), rtol=4e-5, atol=2e-6)
    assert str(jax.make_jaxpr(objective)(rates)).count("scan[") == 1


def test_explicit_typed_operator_matches_across_layouts_and_differentiates() -> (  # noqa: PLR0914
    None
):
    """Explicit RK stages include typed operator drift for every state layout."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    axes = AxisCollection({
        "loc": Axis(
            name="loc",
            kind="categorical",
            size=2,
            labels=("a", "b"),
        ),
        "imm": Axis(
            name="imm",
            kind="categorical",
            size=3,
            labels=("x0", "x1", "x2"),
        ),
    })
    system = OpSystemSystem(
        spec={
            "kind": "expr",
            "axes": [
                {"name": "loc", "coords": ["a", "b"]},
                {
                    "name": "imm",
                    "type": "ordinal",
                    "coords": ["x0", "x1", "x2"],
                },
            ],
            "state": ["X[loc, imm]"],
            "equations": {"X[loc, imm]": "0 * X[loc, imm]"},
            "operators": [
                {
                    "kind": "advection",
                    "axis": "imm",
                    "velocity": "speed",
                    "direction": "decreasing",
                    "bc": "reflecting",
                }
            ],
            "initial_state": {"X[loc, imm]": {"shaped": "x0", "axes": ["loc", "imm"]}},
            "factorize_axes": ["loc"],
        }
    )
    times = np.asarray([0.0, 0.1], dtype=np.float64)
    x0 = jnp.asarray([[1.0, 2.0, 4.0], [2.0, 3.0, 5.0]], dtype=jnp.float32)
    state_shape = axes.resolve_shape(("loc", "imm"))

    def parameters(speed: Array) -> dict[str, ParameterValue]:
        return {
            "x0": ParameterValue(x0, state_shape),
            "speed": ParameterValue(speed, ResolvedShape()),
        }

    def engine(layout: StateLayout) -> OpEngineFlepimop2Engine:
        return OpEngineFlepimop2Engine(
            state_change=StateChangeEnum.FLOW,
            config=OpEngineEngineConfig(
                method=SolverMethod.EULER,
                fixed_max_step=0.1,
                state_layout=layout,
                block_axis="loc" if layout is StateLayout.BLOCK else None,
            ),
        )

    speed = jnp.asarray(0.4, dtype=jnp.float32)
    results = {
        layout: engine(layout).run(
            system,
            times,
            {},
            parameters(speed),
            model_state=system.model_state(axes),
        )
        for layout in (StateLayout.FLAT, StateLayout.PYTREE, StateLayout.BLOCK)
    }
    operator = np.asarray(
        build_advection_matrix(3, 1.0, -0.4, bc="reflecting"),
        dtype=np.float32,
    )
    expected = np.asarray(x0) + 0.1 * (np.asarray(x0) @ operator.T)

    for result in results.values():
        np.testing.assert_allclose(
            np.asarray(result[-1, 1:]).reshape(2, 3),
            expected,
            rtol=2e-6,
            atol=2e-7,
        )

    block_engine = engine(StateLayout.BLOCK)
    prepared = block_engine.prepare(
        system,
        times,
        {},
        parameters(speed),
        model_state=system.model_state(axes),
    )
    prepared_result = prepared.run({}, parameters(speed))
    np.testing.assert_allclose(
        prepared_result,
        results[StateLayout.BLOCK],
        rtol=2e-6,
        atol=2e-7,
    )

    def objective(operator_speed: Array) -> Array:
        result = prepared(
            {},
            {
                "x0": x0,
                "speed": operator_speed,
            },
        )
        return result[-1, 1]

    value, gradient = jax.jit(jax.value_and_grad(objective))(speed)
    assert bool(jnp.isfinite(value))
    assert bool(jnp.isfinite(gradient))
    assert float(jnp.abs(gradient)) > 0.0
