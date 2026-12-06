"""Synthetic independent-lane fixed solves using the shared engine methods."""

from __future__ import annotations

import importlib
import importlib.metadata
import time
from itertools import pairwise
from typing import TYPE_CHECKING, cast

import numpy as np
from array_api_compat import device

from op_engine import CoreSolver, ModelCore, array_namespace
from op_engine.core_solver import RunConfig, fixed_step_sizes
from op_engine.model_core import ModelCoreOptions

if TYPE_CHECKING:
    from collections.abc import Callable
    from types import ModuleType

    from op_engine import Array, Scalar


def load_backend(name: str) -> ModuleType:
    """Import an explicitly requested backend without changing process defaults.

    Returns:
        The selected array namespace; CuPy requires an actual CUDA device.

    Raises:
        ValueError: If the backend name is unsupported.
    """
    if name == "jax":
        jax = importlib.import_module("jax")
        jax.config.update("jax_enable_x64", True)  # noqa: FBT003
        jax.config.update("jax_enable_compilation_cache", False)  # noqa: FBT003
        return importlib.import_module("jax.numpy")
    if name not in {"numpy", "torch", "cupy"}:
        msg = f"Unknown backend {name!r}"
        raise ValueError(msg)
    xp = importlib.import_module(name)
    if name == "cupy":
        xp.cuda.Device(0).use()
        xp.zeros(1).sum().get()
    return xp


def synchronize(value: Array, backend: str) -> None:
    """Finish outstanding array work at each measurement boundary."""
    if backend == "jax":
        importlib.import_module("jax").block_until_ready(value)
    elif backend == "cupy":
        importlib.import_module("cupy").cuda.get_current_stream().synchronize()


def to_host(value: Array, backend: str) -> np.ndarray:
    """Explicitly copy validation results outside the timed solver.

    Returns:
        A NumPy view or a completed device-to-host copy.
    """
    if backend == "cupy":
        return cast("np.ndarray", value.get())
    if backend == "torch":
        return cast("np.ndarray", value.numpy())
    return np.asarray(value)


def solve_ensemble(
    initial: Array,
    rates: Array,
    *,
    method: str = "dopri5",
    max_step: float = 0.05,
    loop: str = "unroll",
) -> Array:
    """Integrate independent transfer pairs with a leading replicate axis.

    The ModelCore's two container dimensions are labelled replicate/state here;
    the explicit method operates elementwise on the whole supplied state.
    No adaptive norm, acceptance controller or new numerical step is defined.

    Returns:
        History shaped (output, replicate, state), with outputs at 0, 0.3 and 1.
    """
    xp = array_namespace(initial)
    core = ModelCore(
        initial.shape[0],
        2,
        np.asarray([0.0, 0.3, 1.0]),
        options=ModelCoreOptions(axis_names=("replicate", "state")),
    )
    core.set_initial_state(initial)

    def rhs(_time: Scalar, state: Array) -> Array:
        flow = rates * state[:, 0]
        return cast("Array", xp.stack((-flow, flow), axis=1))

    CoreSolver(core).run(
        rhs,
        config=RunConfig(method=method, fixed_max_step=max_step, fixed_loop=loop),
    )
    assert core.state_array is not None  # noqa: S101 - internal solver invariant
    return core.state_array


def measure(  # noqa: PLR0914, PLR0915 - explicit timing boundaries
    backend: str, size: int, method: str, repeats: int
) -> dict[str, object]:
    """Measure synchronized cold/warm solves and separate observation reductions.

    Returns:
        Timings and analytic/scalar-independent fixture metadata, without a
        timing threshold or scientific certificate claim.

    Raises:
        RuntimeError: If analytic trajectory validation fails.
    """
    setup = time.perf_counter()
    xp = load_backend(backend)
    backend_import_seconds = time.perf_counter() - setup
    rates_np = np.linspace(0.1, 0.7, size)
    initial_np = np.stack((np.linspace(1.0, 1.5, size), np.zeros(size)), axis=1)
    array_setup = time.perf_counter()
    initial = xp.asarray(initial_np, dtype=xp.float64)
    rates = xp.asarray(rates_np, dtype=xp.float64)
    times = np.asarray([0.0, 0.3, 1.0])
    s = initial_np[None, :, 0] * np.exp(-times[:, None] * rates_np[None, :])
    reference = np.stack((s, initial_np[None, :, 0] - s), axis=2)
    synchronize(initial, backend)
    array_setup_seconds = time.perf_counter() - array_setup
    loop = "scan" if backend == "jax" else "unroll"

    def execute(values: Array, local_rates: Array) -> Array:
        return solve_ensemble(values, local_rates, method=method, loop=loop)

    lower_seconds = compile_seconds = None
    function: Callable[[Array, Array], Array] = execute
    if backend == "jax":
        jax = importlib.import_module("jax")
        start = time.perf_counter()
        lowered = jax.jit(execute).lower(initial, rates)
        lower_seconds = time.perf_counter() - start
        start = time.perf_counter()
        function = lowered.compile()
        compile_seconds = time.perf_counter() - start
    synchronize(initial, backend)
    start = time.perf_counter()
    history = function(initial, rates)
    synchronize(history, backend)
    first_seconds = time.perf_counter() - start
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        history = function(initial, rates)
        synchronize(history, backend)
        samples.append(time.perf_counter() - start)
    start = time.perf_counter()
    host = to_host(history, backend)
    copy_seconds = time.perf_counter() - start
    if not np.allclose(host, reference, rtol=1e-7, atol=1e-10):
        msg = "Independent transfer-pair analytic reference check failed"
        raise RuntimeError(msg)
    observation_setup = time.perf_counter()
    observations = xp.asarray(reference[-1, :, 0] + 0.01, dtype=xp.float64)
    synchronize(observations, backend)
    observation_setup_seconds = time.perf_counter() - observation_setup
    namespace = array_namespace(history)
    start = time.perf_counter()
    weights = namespace.exp(-0.5 * ((history[-1, :, 0] - observations) / 0.1) ** 2)
    moments = namespace.stack((namespace.sum(weights), namespace.sum(weights**2)))
    synchronize(moments, backend)
    reduction_seconds = time.perf_counter() - start
    return {
        "status": "success",
        "backend": backend,
        "method": method,
        "iteration_driver": loop,
        "state_shape": list(initial.shape),
        "output_shape": list(history.shape),
        "dtype": str(initial.dtype),
        "device": str(device(initial)),
        "backend_import_seconds": backend_import_seconds,
        "backend_import_contract": "Incremental load after NumPy/core fixture imports",
        "observation_input_setup_seconds": observation_setup_seconds,
        "array_fixture_setup_seconds": array_setup_seconds,
        "trace_lower_seconds": lower_seconds,
        "compile_seconds": compile_seconds,
        "first_execution_seconds": first_seconds,
        "warm_execution_seconds": samples,
        "validation_host_copy_seconds": copy_seconds,
        "first_observation_moment_seconds": reduction_seconds,
        "moment_values": to_host(moments, backend).tolist(),
        "moment_contract": "Floating engineering reduction; not an exact certificate",
        "fixed_internal_steps": sum(
            len(fixed_step_sizes(a, b, 0.05)) for a, b in pairwise(times)
        ),
        "adaptive_accepted_steps": None,
        "adaptive_rejected_steps": None,
        "trajectory_max_absolute_error": float(np.max(np.abs(host - reference))),
        "fixture": "Independent transfer pairs; source=-rate*S, sink=rate*S",
        "backend_version": importlib.metadata.version("jax")
        if backend == "jax"
        else str(xp.__version__),
    }
