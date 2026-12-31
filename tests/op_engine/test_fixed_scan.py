"""Fixed-mesh scan equations, transforms and bounded traced control flow."""

from __future__ import annotations

import importlib
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import pytest

from op_engine import Array, CoreSolver, ModelCore, Scalar, array_namespace, loop_ops
from op_engine.core_solver import RunConfig
from op_engine.loop_ops import LoopAdapter
from op_engine.model_core import ModelCoreOptions

if TYPE_CHECKING:
    from collections.abc import Iterator


def test_long_fixed_scan_example() -> None:
    """The public example checks its solution and gradient independently."""
    import runpy  # noqa: PLC0415
    from pathlib import Path  # noqa: PLC0415

    pytest.importorskip("jax")
    example = Path(__file__).resolve().parents[2] / "examples/fixed_scan.py"
    runpy.run_path(str(example))["main"]()


def _x64_scope() -> Any:  # noqa: ANN401
    """Return a float64 context; older supported JAX has only the experimental one."""
    jax = pytest.importorskip("jax")
    enable = getattr(jax, "enable_x64", None)
    if enable is None:
        enable = importlib.import_module("jax.experimental").enable_x64
    return enable()


@pytest.fixture
def jax_x64() -> Iterator[None]:
    """Scope precision for independent trajectory and derivative checks."""
    with _x64_scope():
        yield


def _solve(  # noqa: PLR0913
    parameters: Array,
    times: np.ndarray,
    *,
    method: str = "rk4",
    loop: str = "scan",
    checkpoint: bool = False,
    store_history: bool = True,
    max_step: float | None = 0.125,
) -> tuple[Array, Array | None]:
    """Solve scalar exponential dynamics with dynamic rate and initial state.

    Returns:
        Final state and optional trajectory.
    """
    xp = array_namespace(parameters)
    core = ModelCore(
        1,
        1,
        times,
        options=ModelCoreOptions(dtype=np.float64, store_history=store_history),
    )
    core.set_initial_state(xp.reshape(parameters[1], (1, 1)))

    def rhs(_time: Scalar, state: Array) -> Array:
        return cast("Array", parameters[0] * state)

    solver = CoreSolver(core)
    solver.run(
        rhs,
        config=RunConfig(
            method=method,
            fixed_loop=loop,
            fixed_checkpoint=checkpoint,
            fixed_max_step=max_step,
        ),
    )
    assert solver.last_adaptive_schedule is None
    assert solver.last_nonlinear_diagnostics is None
    assert core.current_step == core.n_timesteps - 1
    return core.get_current_state(), core.state_array


@pytest.mark.usefixtures("jax_x64")
@pytest.mark.parametrize("method", ["euler", "heun", "rk4", "dopri5"])
@pytest.mark.parametrize("store_history", [False, True])
def test_fixed_scan_preserves_method_and_output_mesh(
    method: str, *, store_history: bool
) -> None:
    """Independent stability polynomials distinguish full from half steps."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    coefficients = {
        "euler": [1, 1],
        "heun": [1, 1, 1 / 2],
        "rk4": [1, 1, 1 / 2, 1 / 6, 1 / 24],
        "dopri5": [1, 1, 1 / 2, 1 / 6, 1 / 24, 1 / 120, 1 / 600],
    }
    parameters = jnp.asarray([-1.3, 2.0])
    times = np.asarray([0.0, 0.25, 1.0])
    final, history = jax.jit(
        lambda p: _solve(p, times, method=method, store_history=store_history)
    )(parameters)
    factor = np.polynomial.polynomial.polyval(-1.3 * 0.125, coefficients[method])
    expected = 2.0 * factor ** np.asarray([0, 2, 8])
    np.testing.assert_allclose(final, [[expected[-1]]], rtol=2e-14)
    assert array_namespace(final) is jnp
    if store_history:
        np.testing.assert_allclose(history, expected[:, None, None], rtol=2e-14)
    else:
        assert history is None


@pytest.mark.usefixtures("jax_x64")
@pytest.mark.parametrize("checkpoint", [False, True])
def test_fixed_scan_gradients_and_vmap(*, checkpoint: bool) -> None:
    """Rates and initial states stay dynamic through jit, grad and vmap."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    times = np.asarray([0.0, 0.25, 1.0])

    def objective(parameters: Array) -> Array:
        final, _ = _solve(parameters, times, checkpoint=checkpoint, store_history=False)
        return final[0, 0]

    parameters = np.asarray([[-1.3, 2.0], [-0.4, 1.5]])
    actual = jax.jit(jax.vmap(jax.value_and_grad(objective)))(jnp.asarray(parameters))
    rate, initial = parameters.T
    z = rate / 8
    factor = 1 + z + z**2 / 2 + z**3 / 6 + z**4 / 24
    derivative = 1 + z + z**2 / 2 + z**3 / 6
    expected = initial * factor**8
    np.testing.assert_allclose(actual[0], expected, rtol=2e-14)
    np.testing.assert_allclose(actual[1][:, 0], initial * factor**7 * derivative)
    np.testing.assert_allclose(actual[1][:, 1], factor**8)


@pytest.mark.usefixtures("jax_x64")
@pytest.mark.parametrize("times", [[0.0], [0.0, 0.125]])
def test_empty_and_one_step_mesh(times: list[float]) -> None:
    """No scan iterations are needed for an initial state or a single step."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    actual, _ = jax.jit(lambda p: _solve(p, np.asarray(times)))(jnp.asarray([0.0, 3.0]))
    np.testing.assert_array_equal(actual, [[3.0]])


@pytest.mark.usefixtures("jax_x64")
@pytest.mark.parametrize("method", ["heun", "rk4", "dopri5"])
def test_scan_splits_declared_forcing_jumps(method: str) -> None:
    """A jump inside an output interval uses one-sided endpoint stages."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    def solve(initial: Array) -> Array:
        core = ModelCore(1, 1, np.asarray([0.0, 1.0]))
        core.set_initial_state(initial)

        def rhs(time: Scalar, state: Array) -> Array:
            return jnp.ones_like(state) * jnp.where(time < 0.375, 2.0, -1.0)

        CoreSolver(core).run(
            rhs,
            config=RunConfig(
                method=method,
                fixed_loop="scan",
                forcing_breakpoints=(0.375,),
                fixed_max_step=0.25,
            ),
        )
        return core.get_current_state()

    actual = jax.jit(solve)(jnp.asarray([[1.0]]))
    np.testing.assert_allclose(actual, [[1.0 + 2.0 * 0.375 - 0.625]], atol=2e-15)


@pytest.mark.parametrize("method", ["euler", "heun", "rk4", "dopri5"])
def test_numpy_auto_preserves_eager_bytes(method: str) -> None:
    """An unregistered namespace retains the existing arithmetic path."""
    parameters = np.asarray([-1.3, 2.0])
    times = np.asarray([0.0, 0.25, 1.0])
    eager = _solve(parameters, times, method=method, loop="unroll")
    automatic = _solve(parameters, times, method=method, loop="auto")
    for actual, expected in zip(automatic, eager, strict=True):
        assert actual is not None
        assert expected is not None
        assert actual.tobytes() == expected.tobytes()


def test_fixed_loop_validation() -> None:
    """Unsupported modes fail before silently choosing another algorithm."""
    assert RunConfig().fixed_loop == "unroll"
    with pytest.raises(ValueError, match="fixed_loop"):
        RunConfig(fixed_loop="unknown")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="fixed_checkpoint"):
        RunConfig(fixed_checkpoint=1)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="fixed explicit"):
        RunConfig(fixed_loop="scan", adaptive=True)
    with pytest.raises(ValueError, match="fixed explicit"):
        RunConfig(fixed_loop="auto", method="implicit-euler")
    with pytest.raises(ValueError, match="requires a loop adapter"):
        _solve(np.asarray([-1.0, 1.0]), np.asarray([0.0, 1.0]))


def test_checkpoint_requires_adapter_support(monkeypatch: pytest.MonkeyPatch) -> None:
    """A custom adapter must explicitly provide rematerialization."""
    namespace = array_namespace(np.asarray([1.0]))
    monkeypatch.setattr(
        loop_ops,
        "_LOOP_ADAPTERS",
        {
            namespace.__name__: LoopAdapter(
                scan=lambda _body, initial, _xs: (initial, None)
            )
        },
    )
    with pytest.raises(ValueError, match="does not support checkpointing"):
        _solve(np.asarray([-1.0, 1.0]), np.asarray([0.0, 1.0]), checkpoint=True)


@pytest.mark.usefixtures("jax_x64")
def test_traced_graph_keeps_one_scan_as_step_count_grows() -> None:
    """Graph structure, rather than noisy wall time, guards against unrolling."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    graphs = [
        jax.make_jaxpr(
            lambda p, count=count: _solve(
                p, np.linspace(0.0, 1.0, count + 1), max_step=None
            )[0]
        )(jnp.asarray([-1.0, 2.0])).jaxpr
        for count in (50, 200)
    ]
    scans = [
        [eq for eq in graph.eqns if eq.primitive.name == "scan"] for graph in graphs
    ]
    assert [len(items) for items in scans] == [1, 1]
    assert [items[0].params["length"] for items in scans] == [49, 199]
    assert len(graphs[0].eqns) == len(graphs[1].eqns)
    assert len(scans[0][0].params["jaxpr"].jaxpr.eqns) == len(
        scans[1][0].params["jaxpr"].jaxpr.eqns
    )


SAVE_GRID_TIMES = np.asarray([0.0, 0.1, 0.35, 0.4, 1.0])


def _backend(backend: str) -> Any:  # noqa: ANN401
    """Resolve an explicitly selected namespace for save-grid contracts.

    Returns:
        Numerical array module.
    """
    if backend == "numpy":
        return np
    return pytest.importorskip("jax.numpy" if backend == "jax" else "torch")


def _host(value: Any) -> np.ndarray:  # noqa: ANN401
    """Copy eager values to NumPy for exact comparison.

    Returns:
        Host array.
    """
    return np.asarray(value.detach().numpy() if hasattr(value, "detach") else value)


def _row_update(backend: str, rows: list[int]) -> Any:  # noqa: ANN401
    """Build a functional leading-row write for an eager Python loop adapter.

    Returns:
        ``update(buffer, index, value)`` recording each buffer's row count.
    """
    module = _backend(backend)

    def update(buffer: Any, index: Any, value: Any) -> Any:  # noqa: ANN401
        rows.append(int(buffer.shape[0]))
        if backend == "numpy":
            result = np.array(buffer, copy=True)
            result[int(index)] = value
            return result
        if backend == "jax":
            return buffer.at[index].set(value)
        position = module.reshape(index, (1,)).to(module.int64)
        return buffer.index_copy(0, position, module.unsqueeze(value, 0))

    return update


def _eager_loop(body: Any, carry: Any, inputs: Any) -> tuple[Any, Any]:  # noqa: ANN401
    """Iterate a scan body in Python; the save-grid driver stacks nothing.

    Returns:
        Final carry and ``None`` stacked outputs.
    """
    for index in range(int(inputs[0].shape[0])):
        carry, output = body(carry, tuple(value[index] for value in inputs))
        assert output is None
    return carry, None


def _forced_solve(module: Any, rate: Any, method: str, loop: str) -> Any:  # noqa: ANN401
    """Solve a forced three-state model on a non-uniform output grid.

    Returns:
        Stored trajectory with shape ``(outputs, 3, 1)``.
    """
    core = ModelCore(3, 1, SAVE_GRID_TIMES, options=ModelCoreOptions(dtype=np.float64))
    initial = module.asarray([[0.9], [0.1], [0.0]], dtype=module.float64)
    core.set_initial_state(initial)

    def rhs(time: Scalar, state: Array) -> Array:
        xp = array_namespace(state)
        scale = xp.where(xp.asarray(time) < 0.9, 1.0, 0.4)
        infection = rate * scale * state[0] * state[1]
        return cast(
            "Array",
            xp.stack([-infection, infection - 0.3 * state[1], 0.3 * state[1]]),
        )

    CoreSolver(core).run(
        rhs,
        config=RunConfig(
            method=method,
            fixed_loop=loop,
            fixed_max_step=0.07,
            forcing_breakpoints=(0.9,),
        ),
    )
    return core.state_array


@pytest.mark.parametrize("method", ["euler", "heun", "rk4", "dopri5"])
@pytest.mark.parametrize("backend", ["numpy", "jax", "torch"])
def test_save_grid_rows_match_eager_loop_bits(
    backend: str, method: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An adapter update writes output rows, not per-step states, exactly."""
    module = _backend(backend)
    jax_x64 = _x64_scope() if backend == "jax" else nullcontext()
    with jax_x64:
        rate = module.asarray(2.3, dtype=module.float64)
        expected = _forced_solve(module, rate, method, "unroll")
        rows: list[int] = []
        namespace = array_namespace(rate).__name__
        monkeypatch.setattr(
            loop_ops,
            "_LOOP_ADAPTERS",
            {
                namespace: LoopAdapter(
                    scan=_eager_loop, update=_row_update(backend, rows)
                )
            },
        )
        actual = _forced_solve(module, rate, method, "scan")
    assert array_namespace(actual) is array_namespace(expected)
    assert _host(actual).tobytes() == _host(expected).tobytes()
    # ceil(width / 0.07) steps on 0.1, 0.25, 0.05, then 0.5 and 0.1 split at 0.9.
    assert len(rows) == 2 + 4 + 1 + 8 + 2
    assert set(rows) == {len(SAVE_GRID_TIMES) - 1}


@pytest.mark.parametrize("backend", ["jax", "torch"])
def test_save_grid_rows_keep_gradients(
    backend: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reverse mode through overwritten rows matches the eager stepping loop.

    NumPy is excluded because it has no automatic differentiation.
    """
    module = _backend(backend)
    if backend == "jax":
        jax = pytest.importorskip("jax")
        jax_x64 = _x64_scope()

        def gradient(loop: str) -> np.ndarray:
            return _host(
                jax.grad(
                    lambda rate: module.sum(
                        _forced_solve(module, rate, "dopri5", loop) ** 2
                    )
                )(module.asarray(2.3))
            )

    else:
        jax_x64 = nullcontext()

        def gradient(loop: str) -> np.ndarray:
            rate = module.tensor(2.3, dtype=module.float64, requires_grad=True)
            loss = (_forced_solve(module, rate, "dopri5", loop) ** 2).sum()
            return _host(module.autograd.grad(loss, rate)[0])

    with jax_x64:
        expected = gradient("unroll")
        namespace = array_namespace(module.ones(1)).__name__
        monkeypatch.setattr(
            loop_ops,
            "_LOOP_ADAPTERS",
            {namespace: LoopAdapter(scan=_eager_loop, update=_row_update(backend, []))},
        )
        actual = gradient("scan")
    np.testing.assert_allclose(actual, expected, rtol=1e-14)


@pytest.mark.usefixtures("jax_x64")
def test_jax_scan_carries_save_grid_not_per_step_states() -> None:
    """The traced scan has no per-step stacked output; its row buffer is fixed."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    times = np.linspace(0.0, 1.0, 5)
    for max_step in (1 / 48, 1 / 192):
        graph = jax.make_jaxpr(
            lambda p, step=max_step: _solve(p, times, max_step=step)[1]
        )(jnp.asarray([-1.0, 2.0])).jaxpr
        (scan,) = [eq for eq in graph.eqns if eq.primitive.name == "scan"]
        shapes = [var.aval.shape for var in scan.outvars]
        assert scan.params["length"] in {47, 191}
        assert all(scan.params["length"] not in shape for shape in shapes)
        assert (len(times) - 1, 1, 1) in shapes


@pytest.mark.usefixtures("jax_x64")
@pytest.mark.parametrize("checkpoint", [False, True])
@pytest.mark.parametrize("method", ["euler", "heun", "rk4", "dopri5"])
def test_jax_save_grid_matches_stacked_scan_bits(
    method: str, monkeypatch: pytest.MonkeyPatch, *, checkpoint: bool
) -> None:
    """Values equal the stack-then-gather scan exactly; gradients to roundoff."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")

    def run() -> tuple[np.ndarray, np.ndarray]:
        def history(parameters: Array) -> Array:
            return cast(
                "Array",
                _solve(
                    parameters,
                    SAVE_GRID_TIMES,
                    method=method,
                    checkpoint=checkpoint,
                    max_step=0.07,
                )[1],
            )

        parameters = jnp.asarray([-1.3, 2.0])
        values = jax.jit(history)(parameters)
        gradient = jax.jit(jax.grad(lambda p: jnp.sum(history(p) ** 2)))(parameters)
        return np.asarray(values), np.asarray(gradient)

    save_grid = run()
    monkeypatch.setattr(
        loop_ops,
        "_LOOP_ADAPTERS",
        {"jax.numpy": LoopAdapter(scan=jax.lax.scan, checkpoint=jax.checkpoint)},
    )
    stacked = run()
    assert save_grid[0].tobytes() == stacked[0].tobytes()
    # XLA may order the transposed programs differently, so no bitwise claim.
    np.testing.assert_allclose(save_grid[1], stacked[1], rtol=1e-13)
