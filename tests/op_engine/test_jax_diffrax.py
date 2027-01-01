"""Current compiler/native Diffrax boundary and separately qualified transforms."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from itertools import pairwise
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from benchmarks.compiled_hierarchical import compiled_hierarchical_term
from benchmarks.hierarchical_ode import (
    HierarchicalProblem,
    initial_state,
    nominal_parameters,
    reference_rhs,
)
from op_engine import CoreSolver, ModelCore
from op_engine.core_solver import RunConfig
from op_engine.diffrax import compiled_diffrax_term, compiled_forcing_times
from op_engine.model_core import ModelCoreOptions

if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from op_engine import Array

jax = pytest.importorskip("jax")
jnp = pytest.importorskip("jax.numpy")
d = pytest.importorskip("diffrax")
compiler = pytest.importorskip("op_system")


def _x64_setting() -> Any:  # noqa: ANN401 - JAX context manager
    """Find the float64 switch of old and new JAX versions.

    Returns:
        The context manager factory.
    """
    enable = getattr(jax, "enable_x64", None)
    return jax.experimental.enable_x64 if enable is None else enable


@pytest.fixture(autouse=True)
def _native_precision() -> Iterator[None]:
    """Enable float64 inside each test and restore the caller's JAX settings."""
    with _x64_setting()(True):  # noqa: FBT003 - JAX setting
        yield


def _compiled(multiplier: int = 1) -> Any:  # noqa: ANN401 - optional compiler artifact
    """Build a current shaped reversible transfer with a scalar return rate.

    Returns:
        Two-template compiler artifact with shaped rates absent from param_names.
    """
    net = f"{multiplier}*rate[group]*X[group] - back*Z[group]"
    return compiler.compile_spec({
        "kind": "expr",
        "axes": [{"name": "group", "coords": ["left", "right"]}],
        "state": ["X[group]", "Z[group]"],
        "aliases": {"net[group]": net},
        "equations": {"X[group]": "-net[group]", "Z[group]": "net[group]"},
    })


def _functions(layout: str, dtype: str, *, adaptive: bool = False) -> tuple[Any, Any]:
    """Create the real solve and an independently derived closed-form solution.

    Returns:
        Solve and analytic functions in X-left/right, Z-left/right output order.
    """
    compiled = _compiled()
    assert compiled.param_names == ("back",)
    assert dict(compiled.meta["shaped_params"]) == {"rate": ("group",)}
    term = compiled_diffrax_term(compiled, state_layout=layout)
    times = jnp.asarray([0.0, 0.25, 0.5, 1.0], dtype=getattr(jnp, dtype))
    mesh = jnp.linspace(0, 1, 17, dtype=getattr(jnp, dtype))

    def solve(parameters: Array, adjoint: object) -> Array:
        initial = {"X": parameters[3:], "Z": jnp.zeros(2, dtype=parameters.dtype)}
        y0 = initial if layout == "pytree" else jnp.concatenate(tuple(initial.values()))
        controller = (
            d.PIDController(
                rtol=2e-6 if dtype == "float32" else 2e-9,
                atol=1e-8 if dtype == "float32" else 1e-11,
            )
            if adaptive
            else d.StepTo(mesh)
        )
        solution = d.diffeqsolve(
            term,
            d.Dopri5(scan_kind="bounded"),
            t0=times[0],
            t1=times[-1],
            dt0=jnp.asarray(0.01, dtype=parameters.dtype) if adaptive else None,
            y0=y0,
            args={"rate": parameters[:2], "back": parameters[2]},
            saveat=d.SaveAt(ts=times),
            stepsize_controller=controller,
            adjoint=adjoint,
            max_steps=128 if adaptive else 16,
        )
        result = solution.ys
        return cast(
            "Array",
            (
                jnp.concatenate((result["X"], result["Z"]), axis=1)
                if layout == "pytree"
                else result
            ),
        )

    def reference(parameters: Array) -> Array:
        forward, back, amplitude = parameters[:2], parameters[2], parameters[3:]
        total = forward + back
        first = (
            amplitude[None, :]
            * (back + forward[None, :] * jnp.exp(-times[:, None] * total[None, :]))
            / total[None, :]
        )
        return cast(
            "Array", jnp.concatenate((first, amplitude[None, :] - first), axis=1)
        )

    return solve, reference


@pytest.mark.parametrize("layout", ["flat", "pytree"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_current_compiler_values_changed_args_and_initial_gradients(
    layout: str, dtype: str, *, adaptive: bool
) -> None:
    """Closed-form trajectories and reverse derivatives include runtime IC effects."""
    solve, reference = _functions(layout, dtype, adaptive=adaptive)
    parameters = jnp.asarray([0.7, 1.1, 0.2, 2.0, 3.0], dtype=getattr(jnp, dtype))
    adjoint = d.RecursiveCheckpointAdjoint()
    forward = jax.jit(lambda p: solve(p, adjoint))
    tolerance = 8e-6 if dtype == "float32" else 2e-8
    for values in [parameters, parameters * 1.2]:
        np.testing.assert_allclose(
            forward(values), reference(values), rtol=tolerance, atol=tolerance
        )

    def objective(p: Array) -> Array:
        return cast(
            "Array",
            jnp.sum(solve(p, adjoint)[-1] * jnp.asarray([1, 2, 3, 5], dtype=p.dtype)),
        )

    def analytic(p: Array) -> Array:
        return cast(
            "Array",
            jnp.sum(reference(p)[-1] * jnp.asarray([1, 2, 3, 5], dtype=p.dtype)),
        )

    np.testing.assert_allclose(
        jax.jit(jax.grad(objective))(parameters),
        jax.grad(analytic)(parameters),
        rtol=tolerance * 4,
        atol=tolerance * 4,
    )
    assert forward(parameters).dtype == parameters.dtype


@pytest.mark.parametrize("layout", ["flat", "pytree"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("adaptive", [False, True])
def test_forward_mode_and_independent_parameter_batches(
    layout: str, dtype: str, *, adaptive: bool
) -> None:
    """Fixed/live ForwardMode and independent vmap match analytic derivatives."""
    solve, reference = _functions(layout, dtype, adaptive=adaptive)
    p = jnp.asarray([0.7, 1.1, 0.2, 2.0, 3.0], dtype=getattr(jnp, dtype))

    def evaluate(values: Array) -> Array:
        return cast("Array", solve(values, d.ForwardMode()))

    tolerance = 1e-5 if dtype == "float32" else 3e-8
    np.testing.assert_allclose(
        jax.jit(jax.jacfwd(evaluate))(p),
        jax.jacfwd(reference)(p),
        rtol=tolerance,
        atol=tolerance,
    )
    batch = jnp.stack((p, p * 1.2))
    np.testing.assert_allclose(
        jax.jit(jax.vmap(evaluate))(batch),
        jax.vmap(reference)(batch),
        rtol=tolerance,
        atol=tolerance,
    )


def test_bounded_direct_adjoint_hessian_is_separately_qualified() -> None:
    """Check a float64 PyTree fixed-mesh Hessian against closed-form derivatives."""
    solve, reference = _functions("pytree", "float64")
    p = jnp.asarray([0.7, 1.1, 0.2, 2.0, 3.0], dtype=jnp.float64)

    def objective(values: Array) -> Array:
        return cast("Array", jnp.sum(solve(values, d.DirectAdjoint())[-1] ** 2))

    def analytic(values: Array) -> Array:
        return cast("Array", jnp.sum(reference(values)[-1] ** 2))

    np.testing.assert_allclose(
        jax.jit(jax.hessian(objective))(p),
        jax.hessian(analytic)(p),
        rtol=2e-7,
        atol=2e-7,
    )


def test_equal_layouts_from_different_compiled_models_keep_their_own_rhs() -> None:
    """Same shape/name models and changed values cannot alias a global solve cache."""
    first, second = (
        compiled_diffrax_term(_compiled()),
        compiled_diffrax_term(_compiled(2)),
    )
    y = {"X": jnp.asarray([2.0, 3.0]), "Z": jnp.zeros(2)}
    args = {"rate": jnp.asarray([0.7, 1.1]), "back": jnp.asarray(0.2)}
    np.testing.assert_allclose(first.vf(0.0, y, args)["Z"], [1.4, 3.3])
    np.testing.assert_allclose(second.vf(0.0, y, args)["Z"], [2.8, 6.6])
    other = {**args, "rate": jnp.asarray([1.0, 2.0])}
    np.testing.assert_allclose(first.vf(0.0, y, other)["Z"], [2.0, 6.0])
    np.testing.assert_allclose(first.vf(0.0, y, args)["Z"], [1.4, 3.3])


@pytest.mark.parametrize(
    "fault",
    [
        "host",
        "keys",
        "shape",
        "dtype",
        "parameter_keys",
        "parameter_shape",
        "parameter_dtype",
    ],
)
def test_native_state_parameter_contract_fails_explicitly(fault: str) -> None:
    """The adapter never transfers host arrays, reshapes inputs or drops parameters."""
    term = compiled_diffrax_term(_compiled())
    y: Any = {"X": jnp.asarray([2.0, 3.0]), "Z": jnp.zeros(2)}
    args = {"rate": jnp.asarray([0.7, 1.1]), "back": jnp.asarray(0.2)}
    expected: type[Exception] = ValueError
    if fault == "host":
        y["X"] = np.asarray([2.0, 3.0])
        expected = TypeError
    elif fault == "keys":
        y.pop("Z")
    elif fault == "shape":
        y["X"] = jnp.ones(3)
    elif fault == "dtype":
        y["X"] = jnp.asarray([2, 3])
        expected = TypeError
    elif fault == "parameter_keys":
        args["extra"] = jnp.asarray(1.0)
    elif fault == "parameter_shape":
        args["rate"] = jnp.asarray(0.7)
    else:
        args["rate"] = jnp.asarray([0.7, 1.1], dtype=jnp.float32)
        expected = TypeError
    with pytest.raises(expected, match="Diffrax"):
        term.vf(0.0, y, args)


@pytest.mark.parametrize("case", ["operators", "history", "missing_pytree"])
def test_unsupported_compiler_contributions_are_not_silently_dropped(case: str) -> None:
    """Actual history metadata and declared operators require another driver."""
    compiled = _compiled()
    if case == "operators":
        compiled = replace(compiled, operators=(object(),))
    elif case == "history":
        compiled = compiler.compile_spec({
            "kind": "expr",
            "state": ["x"],
            "equations": {
                "x": (
                    "convolve_history(x, kernel=gamma, window=14, "
                    "kernel_shape=3, kernel_scale=2)"
                )
            },
        })
    else:
        compiled = replace(compiled, pytree_eval_fn=None)
    with pytest.raises(NotImplementedError, match="Diffrax"):
        compiled_diffrax_term(compiled)


def test_bad_rhs_output_is_rejected_without_casting() -> None:
    """A mismatched producer output cannot silently change the numerical dtype."""
    compiled = replace(
        _compiled(),
        pytree_eval_fn=lambda _t, y, **_p: {
            k: value.astype(jnp.float32) for k, value in y.items()
        },
    )
    term = compiled_diffrax_term(compiled)
    with pytest.raises(TypeError, match="output dtype"):
        term.vf(
            0.0,
            {"X": jnp.ones(2), "Z": jnp.zeros(2)},
            {"rate": jnp.ones(2), "back": jnp.asarray(0.2)},
        )


def test_solver_failure_result_remains_available_to_the_caller() -> None:
    """A failed native solve retains Diffrax's explicit result and throw policy."""
    term = compiled_diffrax_term(_compiled())
    arguments = {
        "terms": term,
        "solver": d.Dopri5(scan_kind="bounded"),
        "t0": 0.0,
        "t1": 1.0,
        "dt0": None,
        "y0": {"X": jnp.ones(2), "Z": jnp.zeros(2)},
        "args": {"rate": jnp.ones(2), "back": jnp.asarray(0.2)},
        "stepsize_controller": d.StepTo(jnp.linspace(0, 1, 17)),
        "max_steps": 1,
    }
    result = d.diffeqsolve(**arguments, throw=False)
    assert result.result == d.RESULTS.max_steps_reached
    with pytest.raises(Exception, match="maximum number of solver steps"):
        d.diffeqsolve(**arguments, throw=True)


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_nonlinear_hierarchical_compiler_rhs_matches_independent_cells(
    dtype: str, *, coupled: bool
) -> None:
    """Current aliases, shaped rates and global reductions match scalar balances."""
    problem = HierarchicalProblem(groups=2, local_dimension=2, coupled=coupled)
    term, pack = compiled_hierarchical_term(problem)
    values = jnp.asarray(nominal_parameters(problem), dtype=getattr(jnp, dtype))
    initial = initial_state(problem, values)
    result = jax.jit(term.vf)(0.0, {"A": initial[0], "B": initial[1]}, pack(values))
    expected = reference_rhs(problem, np.asarray(values), np.asarray(initial))
    tolerance = 2e-6 if dtype == "float32" else 1e-12
    np.testing.assert_allclose(
        jnp.stack((result["A"], result["B"])), expected, rtol=tolerance, atol=tolerance
    )


@pytest.mark.parametrize("layout", ["flat", "pytree"])
def test_adaptive_independent_batches_retain_mixed_native_results(layout: str) -> None:
    """An easy trajectory succeeds while a hard lane retains its own step refusal."""
    term = compiled_diffrax_term(_compiled(), state_layout=layout)
    initial = {"X": jnp.ones(2), "Z": jnp.zeros(2)}
    y0 = initial if layout == "pytree" else jnp.concatenate(tuple(initial.values()))

    def solve(rate: Array) -> Any:  # noqa: ANN401 - native result/counters
        result = d.diffeqsolve(
            term,
            d.Dopri5(scan_kind="bounded"),
            t0=0.0,
            t1=1.0,
            dt0=1.0,
            y0=y0,
            args={"rate": jnp.full(2, rate), "back": jnp.asarray(0.0)},
            stepsize_controller=d.PIDController(rtol=1e-9, atol=1e-12),
            saveat=d.SaveAt(t1=True),
            max_steps=1,
            throw=False,
        )
        return result.ys, result.result, result.stats

    rates = jnp.asarray([0.0, 50.0])
    histories, results, stats = jax.jit(jax.vmap(solve))(rates)
    np.testing.assert_array_equal(results == d.RESULTS.successful, [True, False])
    np.testing.assert_array_equal(results == d.RESULTS.max_steps_reached, [False, True])
    np.testing.assert_array_equal(stats["num_accepted_steps"], [1, 0])
    np.testing.assert_array_equal(stats["num_rejected_steps"], [0, 1])
    for index, rate in enumerate(rates):
        expected_history, expected_result, expected_stats = jax.jit(solve)(rate)
        assert bool((results == expected_result)[index])
        for key in stats:
            np.testing.assert_array_equal(stats[key][index], expected_stats[key])
        if layout == "pytree":
            for key, values in histories.items():
                np.testing.assert_array_equal(values[index], expected_history[key])
        else:
            np.testing.assert_array_equal(histories[index], expected_history)


def test_equilibrium_state_control_does_not_qualify_sensitivities() -> None:
    """Retain a wrong one-step derivative and qualify a caller-augmented solve."""
    equations = {"x": "a*x-x*y", "y": "-a*y+x*y"}
    base = compiler.compile_spec({
        "kind": "expr",
        "state": ["x", "y"],
        "equations": equations,
    })
    augmented = compiler.compile_spec({
        "kind": "expr",
        "state": ["x", "y", "sx", "sy"],
        "equations": {
            **equations,
            "sx": "(a-y)*sx-x*sy+x",
            "sy": "y*sx+(x-a)*sy-y",
        },
    })
    expected = np.asarray([
        np.sin(10.0) + 1 - np.cos(10.0),
        1 - np.cos(10.0) - np.sin(10.0),
    ])

    def functions(compiled: Any) -> tuple[Any, Any]:  # noqa: ANN401 - optional native terms
        term = compiled_diffrax_term(compiled)
        initial = {
            name: jnp.asarray(1.0 if name in {"x", "y"} else 0.0)
            for name in compiled.template_shapes
        }

        def solve(rate: Array, adjoint: object) -> Any:  # noqa: ANN401 - native solution
            return d.diffeqsolve(
                term,
                d.Dopri5(scan_kind="bounded"),
                t0=0.0,
                t1=10.0,
                dt0=10.0,
                y0=initial,
                args={"a": rate},
                stepsize_controller=d.PIDController(rtol=1e-9, atol=1e-12),
                saveat=d.SaveAt(t1=True),
                adjoint=adjoint,
                max_steps=512,
                throw=False,
            )

        def states(rate: Array, adjoint: object) -> Array:
            result = solve(rate, adjoint)
            return jnp.stack([result.ys[name][-1] for name in ("x", "y")])

        return solve, states

    solve, states = functions(base)
    rate = jnp.asarray(1.0)
    raw = solve(rate, d.RecursiveCheckpointAdjoint())
    assert raw.result == d.RESULTS.successful
    assert int(raw.stats["num_accepted_steps"]) == 1
    np.testing.assert_array_equal(states(rate, d.RecursiveCheckpointAdjoint()), [1, 1])
    wrong_forward = jax.jit(jax.jacfwd(lambda a: states(a, d.ForwardMode())))(rate)
    wrong_reverse = jax.jit(
        jax.jacrev(lambda a: states(a, d.RecursiveCheckpointAdjoint()))
    )(rate)
    np.testing.assert_allclose(wrong_forward, wrong_reverse, rtol=1e-12, atol=1e-12)
    assert np.max(np.abs(np.asarray(wrong_forward) - expected)) > 100
    augmented_solve, augmented_states = functions(augmented)
    for tolerance_adjoint, derivative in [
        (d.ForwardMode(), jax.jacfwd),
        (d.RecursiveCheckpointAdjoint(), jax.jacrev),
    ]:
        gradient = jax.jit(
            derivative(partial(augmented_states, adjoint=tolerance_adjoint))
        )(rate)
        np.testing.assert_allclose(gradient, expected, rtol=0, atol=2e-7)
    qualified = augmented_solve(rate, d.RecursiveCheckpointAdjoint())
    assert qualified.result == d.RESULTS.successful
    np.testing.assert_allclose(
        [qualified.ys[name][-1] for name in ("sx", "sy")],
        expected,
        rtol=0,
        atol=2e-7,
    )


@pytest.mark.parametrize("native_status", ["refusal", "nonfinite"])
def test_equilibrium_recipe_retains_refusal_and_continues_planned_cases(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, native_status: str
) -> None:
    """Nonfinite native refusal remains inspectable and cannot abort later cases."""
    import json  # noqa: PLC0415 - bounded artifact inspection

    from benchmarks import compiled_adaptive  # noqa: PLC0415 - optional recipe

    original = compiled_adaptive._functions  # noqa: SLF001 - injected numerical boundary

    def functions(name: str) -> Any:  # noqa: ANN401 - native optional functions
        solve, values = original(name)
        if name != "primal-adaptive":
            return solve, values

        def failed(*_args: object) -> SimpleNamespace:
            return SimpleNamespace(
                ys={key: jnp.asarray([jnp.inf]) for key in ("x", "y")},
                result=(
                    d.RESULTS.max_steps_reached
                    if native_status == "refusal"
                    else d.RESULTS.successful
                ),
                stats={
                    "num_steps": 1,
                    "num_accepted_steps": 0,
                    "num_rejected_steps": 1,
                },
            )

        return failed, values

    monkeypatch.setattr(compiled_adaptive, "_functions", functions)
    output = tmp_path / "refused-native"
    with pytest.raises(RuntimeError, match="qualification failed"):
        compiled_adaptive.qualification(output)
    rows = json.loads((output / "rows.json").read_text())
    assert len(rows) == 5
    assert rows[0]["successful"] is (native_status == "nonfinite")
    assert rows[0]["state_error"] is None
    assert rows[0]["control_passed"] is False
    assert all(row["control_passed"] for row in rows[1:])
    assert rows[1]["sensitivity_state_error"] < 2e-7
    assert not (output / "fault.json").exists()
    with np.load(output / "primal-adaptive-solution.npz") as raw:
        assert np.isinf(raw["x"]).all()
    status = json.loads((output / "qualification.json").read_text())
    assert status == {"planned": 5, "recorded": 5, "passed": False}


TABLE_TIMES = (0.0, 0.3, 1.0, 1.7, 2.5)
TABLE = np.asarray([[0.0, 1.0], [2.0, -1.0], [0.5, 3.0], [1.5, 0.0], [-1.0, 2.0]])


def _forced(mode: str) -> Any:  # noqa: ANN401 - optional compiler artifact
    """Compile decay with one forcing table per group.

    Returns:
        Model of ``x' = -decay*x + force(t)``.
    """
    return compiler.compile_spec({
        "kind": "expr",
        "axes": [
            {"name": "time", "type": "continuous", "coords": list(TABLE_TIMES)},
            {"name": "group", "coords": ["left", "right"]},
        ],
        "time_interpolation": mode,
        "state": ["x[group]"],
        "equations": {"x[group]": "-decay*x[group] + force[time,group]"},
    })


def _forced_exact(
    mode: str, table: np.ndarray, decay: float, start: float, end: float
) -> np.ndarray:
    """Solve each smooth piece in closed form, with one as the initial value.

    Returns:
        State of both groups at the end.
    """
    times = np.asarray(TABLE_TIMES)
    state = np.ones(2)
    points = [start, *(t for t in TABLE_TIMES if start < t < end), end]
    for left, right in pairwise(points):
        if mode == "linear":
            ends = np.asarray([
                [np.interp(t, times, column) for column in table.T]
                for t in (left, right)
            ])
        else:
            row = max(int(np.searchsorted(times, left, side="right")) - 1, 0)
            ends = table[[row, row]]
        slope = (ends[1] - ends[0]) / (right - left)
        particular = ends / decay - slope / decay**2
        state = particular[1] + (state - particular[0]) * np.exp(
            -decay * (right - left)
        )
    return state


def _forced_solve(
    mode: str, table: Array, decay: Array, *, layout: str = "pytree", **options: object
) -> Array:
    """Solve the forced model adaptively from before a table time to after the last.

    Returns:
        Final state of both groups.
    """
    compiled = _forced(mode)
    dtype = table.dtype
    solution = d.diffeqsolve(
        compiled_diffrax_term(compiled, state_layout=layout),
        d.Dopri5(scan_kind="bounded"),
        t0=jnp.asarray(0.1, dtype),
        t1=jnp.asarray(2.9, dtype),
        dt0=jnp.asarray(0.05, dtype),
        y0={"x": jnp.ones(2, dtype)} if layout == "pytree" else jnp.ones(2, dtype),
        args={"decay": decay, "force": table},
        stepsize_controller=d.ClipStepSizeController(
            d.PIDController(
                rtol=1e-6 if dtype == jnp.float32 else 1e-10,
                atol=1e-7 if dtype == jnp.float32 else 1e-12,
            ),
            **compiled_forcing_times(compiled, dtype=dtype),
        ),
        max_steps=512,
        **options,
    )
    return cast("Array", solution.ys["x"] if layout == "pytree" else solution.ys)[-1]


@pytest.mark.parametrize("mode", ["linear", "previous"])
@pytest.mark.parametrize("layout", ["flat", "pytree"])
@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_tables_match_the_exact_solution(mode: str, layout: str, dtype: str) -> None:
    """Values and table and rate gradients agree with each closed-form piece."""
    table = jnp.asarray(TABLE, dtype)
    decay = jnp.asarray(0.8, dtype)
    tolerance = 2e-5 if dtype == "float32" else 1e-8

    def final(values: Array, rate: Array) -> Array:
        return _forced_solve(mode, values, rate, layout=layout)

    exact = partial(_forced_exact, mode, start=0.1, end=2.9)
    result = jax.jit(final)(table, decay)
    assert str(result.dtype) == dtype
    np.testing.assert_allclose(result, exact(TABLE, 0.8), rtol=tolerance)

    gradient, slope = jax.jit(
        jax.grad(lambda values, rate: final(values, rate).sum(), argnums=(0, 1))
    )(table, decay)
    step = 1e-5
    expected = np.zeros_like(TABLE)
    for index in np.ndindex(TABLE.shape):
        change = np.zeros_like(TABLE)
        change[index] = step
        high, low = exact(TABLE + change, 0.8), exact(TABLE - change, 0.8)
        expected[index] = (high - low).sum() / (2 * step)
    np.testing.assert_allclose(gradient, expected, atol=10 * tolerance)
    difference = exact(TABLE, 0.8 + step) - exact(TABLE, 0.8 - step)
    np.testing.assert_allclose(
        slope, difference.sum() / (2 * step), rtol=max(10 * tolerance, 1e-7)
    )


@pytest.mark.parametrize("mode", ["linear", "previous"])
def test_batched_tables_match_separate_solves(mode: str) -> None:
    """Each member of a batch has its own table."""
    decay = jnp.asarray(0.8)
    tables = jnp.stack([jnp.asarray(TABLE), -0.5 * jnp.asarray(TABLE)])
    batch = jax.vmap(lambda table: _forced_solve(mode, table, decay))(tables)
    for result, table in zip(batch, tables, strict=True):
        exact = _forced_exact(mode, np.asarray(table), 0.8, 0.1, 2.9)
        np.testing.assert_allclose(result, exact, rtol=1e-8)


@pytest.mark.parametrize("mode", ["linear", "previous"])
def test_tables_match_the_op_engine_solver(mode: str) -> None:
    """Both solvers see the same forcing, also at the jumps."""
    compiled = _forced(mode)
    core = ModelCore(
        2,
        1,
        np.asarray([0.1, *TABLE_TIMES[1:], 2.9]),
        options=ModelCoreOptions(dtype=np.dtype("float64")),
    )
    core.set_initial_state(jnp.ones((2, 1)))
    CoreSolver(core).run(
        lambda t, state: jnp.reshape(
            compiled.eval_fn(
                t, jnp.reshape(state, (2,)), decay=0.8, force=jnp.asarray(TABLE)
            ),
            (2, 1),
        ),
        config=RunConfig(
            method="dopri5",
            fixed_max_step=0.02,
            forcing_breakpoints=compiled.meta["forcing_breakpoints"],
        ),
    )
    result = _forced_solve(mode, jnp.asarray(TABLE), jnp.asarray(0.8))
    np.testing.assert_allclose(result, core.get_current_state()[:, 0], rtol=1e-8)


@pytest.mark.parametrize("mode", ["linear", "previous"])
def test_fixed_mesh_keeps_its_order_across_table_times(mode: str) -> None:
    """A mesh with the table times has order five, and one without them has not.

    For jumps the mesh also has the last time before each jump, so that no step
    evaluates the table on both sides.
    """
    compiled = _forced(mode)
    term = compiled_diffrax_term(compiled)
    exact = _forced_exact(mode, TABLE, 0.8, 0.1, 2.9)
    times = compiled_forcing_times(compiled, dtype="float64")
    jumps = times["jump_ts"]
    inside = jnp.asarray(TABLE_TIMES[1:])

    def error(pieces: int, *, aligned: bool) -> float:
        points = jnp.concatenate([jnp.asarray([0.1, 2.9]), inside[: 4 * aligned]])
        points = jnp.sort(points)
        mesh = jnp.concatenate([
            jnp.linspace(a, b, pieces, endpoint=False) for a, b in pairwise(points)
        ])
        if aligned and jumps is not None:
            mesh = jnp.concatenate([mesh, jnp.nextafter(jumps, -jnp.inf)])
        mesh = jnp.append(jnp.sort(mesh), 2.9)
        solution = d.diffeqsolve(
            term,
            d.Dopri5(),
            t0=mesh[0],
            t1=mesh[-1],
            dt0=None,
            y0={"x": jnp.ones(2)},
            args={"decay": jnp.asarray(0.8), "force": jnp.asarray(TABLE)},
            stepsize_controller=d.StepTo(mesh),
        )
        return float(np.abs(solution.ys["x"][-1] - exact).max())

    assert np.log2(error(2, aligned=True) / error(4, aligned=True)) > 4.5
    assert error(20, aligned=False) > 100 * error(4, aligned=True)


def test_forcing_times_of_each_kind_of_table() -> None:
    """Linear tables have kinks, held tables have jumps, and others have neither."""
    linear = compiled_forcing_times(_forced("linear"), dtype="float64")
    assert linear["jump_ts"] is None
    np.testing.assert_array_equal(linear["step_ts"], TABLE_TIMES)
    held = compiled_forcing_times(_forced("previous"), dtype="float32")
    assert held["step_ts"] is None
    assert str(held["jump_ts"].dtype) == "float32"
    np.testing.assert_array_equal(held["jump_ts"], np.float32(TABLE_TIMES[1:]))
    neither = {"step_ts": None, "jump_ts": None}
    assert compiled_forcing_times(_compiled(), dtype="float64") == neither


def test_forcing_times_refuse_unusable_precision() -> None:
    """Times that collapse, other dtypes and unknown metadata are errors."""
    compiled = _forced("linear")
    close = replace(
        compiled, meta=dict(compiled.meta) | {"time_coordinates": (1.0, 1.0 + 1e-12)}
    )
    assert compiled_forcing_times(close, dtype="float64")["step_ts"] is not None
    with pytest.raises(ValueError, match="distinct in float32"):
        compiled_forcing_times(close, dtype="float32")
    for dtype in ("float16", None):
        with pytest.raises(TypeError, match="float32 or float64"):
            compiled_forcing_times(compiled, dtype=dtype)
    meta = {k: v for k, v in compiled.meta.items() if k != "time_coordinates"}
    with pytest.raises(NotImplementedError, match="table metadata"):
        compiled_forcing_times(replace(compiled, meta=meta), dtype="float64")


def test_table_without_its_time_axis_is_refused() -> None:
    """A table has the shape of all its axes, including time."""
    term = compiled_diffrax_term(_forced("linear"))
    args = {"decay": jnp.asarray(0.8), "force": jnp.ones(2)}
    with pytest.raises(ValueError, match=r"args\[force\] shape must be \(5, 2\)"):
        term.vf(jnp.asarray(0.0), {"x": jnp.ones(2)}, args)


def _held(*times: float) -> Any:  # noqa: ANN401 - optional compiler artifact
    """Compile ``x' = f(t)`` with a held table, so that x is the exact integral.

    Returns:
        The compiled model.
    """
    return compiler.compile_spec({
        "kind": "expr",
        "axes": [{"name": "time", "type": "continuous", "coords": list(times)}],
        "time_interpolation": "previous",
        "state": ["x"],
        "equations": {"x": "0*x + f[time]"},
    })


@pytest.mark.parametrize(
    ("dtype", "x64"), [("float32", True), ("float32", False), ("float64", True)]
)
@pytest.mark.parametrize("jump", [0.7, 0.3, 0.0, -0.7, 1.1])
def test_times_around_a_jump_use_one_side_each(
    jump: float, dtype: str, *, x64: bool
) -> None:
    """A single Euler step on each side is exact, also if float32 rounds down."""
    with _x64_setting()(x64):
        compiled = _held(-3.0, jump)
        term = compiled_diffrax_term(compiled)
        jumps = compiled_forcing_times(compiled, dtype=dtype)["jump_ts"]
        before = jnp.where(
            jumps == 0, -jnp.finfo(dtype).tiny, jnp.nextafter(jumps, -jnp.inf)
        )
        args = {"f": jnp.asarray([0.0, 1.0], dtype)}
        y0 = {"x": jnp.asarray(0.0, dtype)}
        assert float(term.vf(before[0], y0, args)["x"]) == 0
        assert float(term.vf(jumps[0], y0, args)["x"]) == 1
        ends = jnp.asarray([-2.0, jump + 1.0], dtype)
        mesh = jnp.sort(jnp.concatenate([ends, jumps, before]))
        solution = d.diffeqsolve(
            term,
            d.Euler(),
            t0=mesh[0],
            t1=mesh[-1],
            dt0=None,
            y0=y0,
            args=args,
            stepsize_controller=d.StepTo(mesh),
        )
        np.testing.assert_allclose(solution.ys["x"][-1], 1.0, rtol=5e-7)


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_ending_before_a_jump_leaves_its_row_unused(dtype: str) -> None:
    """The advice to end just before a jump avoids rejected steps."""
    compiled = _held(0.0, 1.0, 2.0)
    args = {"f": jnp.asarray([1.0, 0.0, 2.0], dtype)}
    controller = d.ClipStepSizeController(
        d.PIDController(rtol=1e-5, atol=1e-7),
        **compiled_forcing_times(compiled, dtype=dtype),
    )

    def solve(table: Array) -> Any:  # noqa: ANN401 - Diffrax solution
        return d.diffeqsolve(
            compiled_diffrax_term(compiled),
            d.Dopri5(),
            t0=jnp.asarray(0.0, dtype),
            t1=jnp.nextafter(jnp.asarray(2.0, dtype), -jnp.inf),
            dt0=jnp.asarray(0.1, dtype),
            y0={"x": jnp.asarray(0.0, dtype)},
            args={"f": table},
            stepsize_controller=controller,
            max_steps=64,
        )

    solution = solve(args["f"])
    assert int(solution.stats["num_rejected_steps"]) == 0
    np.testing.assert_allclose(solution.ys["x"][-1], 1.0, rtol=5e-7)
    gradient = jax.grad(lambda table: solve(table).ys["x"][-1])(args["f"])
    np.testing.assert_allclose(gradient, [1.0, 1.0, 0.0], atol=1e-6)
    assert float(gradient[2]) == 0


@pytest.mark.parametrize(
    "output", [1, 1.0, True, np.float64(1.0), "int32", "bool", "float16", "complex64"]
)
def test_table_models_still_refuse_malformed_output(output: object) -> None:
    """Only float64 is converted; other producer output is an error."""
    value = jnp.ones((), output) if isinstance(output, str) else output
    compiled = replace(_held(0.0, 1.0), pytree_eval_fn=lambda *_, **__: {"x": value})
    with pytest.raises(TypeError, match="RHS output"):
        compiled_diffrax_term(compiled).vf(
            jnp.float32(0.0),
            {"x": jnp.float32(0.0)},
            {"f": jnp.zeros(2, "float32")},
        )
