# Backend and solve-strategy boundaries

`op_engine` selects the numerical namespace from the state array with
`array_api_compat.array_namespace()`. This supports arrays with the standard
`__array_namespace__` protocol and native arrays such as `torch.Tensor`
through compatibility namespaces. Explicit,
dense linearly implicit, and IMEX methods use that namespace's Array-API
operations, including `linalg.solve`. The numerical method does not change when
the array namespace changes.

Namespace portability and automatic differentiation are related but distinct.
The Array API does not define `grad`, `jit`, or traced control flow. A namespace
such as JAX can nevertheless differentiate the ordinary `op_engine` methods
because their fixed-step numerical operations remain in that namespace.
CPU PyTorch tests qualify `ModelCore` initialization and complete fixed and
adaptive explicit runs with float32/float64 and optional history, plus a
representative fixed-step kernel with PyTorch autograd. Configure the dtype
using NumPy-compatible values such as `ModelCoreOptions(dtype=np.float32)`;
`ModelCore` resolves that dtype in the initial state's namespace. Compiler
integration and complete method qualification remain provider/backend
capabilities rather than consequences of namespace selection.

The namespace-aware `build_advection_matrix` and `build_diffusion_matrix`
builders use a floating `reference` array's dtype directly, including float32
when JAX x64 is enabled. Integer references select a floating result so physical
coefficients are not truncated. Geometry remains static; coefficients can remain
dynamic for JAX JIT/AD and CPU Torch AD.

See the [required CPU qualification matrix](backend-qualification.md) for
method, precision, AD, replay and hardware evidence, and the exact local/CI
commands. Optional availability-gated baseline cases do not establish required
qualification.

## Portable fixed-step methods

With JAX state, fixed-step Euler, Heun, RK4, Dormand--Prince, dense IMEX
(including paired ARK3), and dense linearly implicit methods can be used inside
`jax.jit` and differentiated with `jax.grad`. Dynamic values can include the
initial state, RHS parameters, dense operator values, and Jacobian values. The
time grid, method selection, state shape, and Python solver configuration are
structural inputs and must remain static during a trace.

Sparse acceleration is backend-specific. SciPy sparse solves are not a JAX
differentiation path; use dense JAX operators when gradients through a solve are
required.

The built-in adaptive controller is an eager Python controller. It preserves a
JAX array namespace, and `jax.grad` can differentiate the numerical operations
on the branch accepted by the nominal solve. Step acceptance itself extracts
scalar error values and uses Python loops and branches, however, so a live
`adaptive=True` solve is not a JAX-`jit`-compatible execution path. This
limitation belongs to the controller, not to the explicit Runge--Kutta, IMEX,
or linearly implicit formulas.

## Adaptive-controller boundary

After a successful adaptive run, `CoreSolver.last_adaptive_schedule` contains
the accepted internal step sizes. A new solver can pass that value to
`replay_adaptive_schedule`. Replay skips error norms and acceptance decisions,
but invokes the same high-order Array-API step kernels. The static schedule can
therefore be used inside `jax.jit(jax.value_and_grad(...))` while parameters,
initial state, dense operators, and Jacobians remain dynamic.

The resulting derivative is conditional on the recorded mesh. This is also the
branchwise meaning of an eager live-adaptive gradient: neither mode differentiates
the discrete accept/reject decision. Refresh the schedule as optimization
parameters move, and always refresh it after a material model or tolerance
change. A recorded schedule checks producing method, state layout, relevant kernel
configuration, and optional structural model identity before replay. Backend,
dtype and fitted values can change; manually constructed meshes remain
unverified unless provenance is required. See the
[replay contract and refresh example](replay-provenance.md).

Core schedule replay retains the eager Python loop by default. Select
`RunConfig(replay_loop="auto")` to use a namespace's registered scan driver,
or `replay_loop="scan"` to require one. JAX supplies `lax.scan`; NumPy,
PyTorch, and CuPy retain their original eager paths under `"auto"`. Set
`replay_checkpoint=True` to rematerialize the scan body during reverse mode.
The default `replay_loop="unroll"` preserves existing behavior for every
namespace. These options affect frozen-mesh replay, not live adaptive runs
or fixed-step `run`.

The rolled driver invokes the same accepted-step kernels, including the two
half steps used by adaptive Euler and RK4. It preserves Dormand--Prince FSAL
reuse and selects stored output states from the internal mesh. Explicit
methods, dense IMEX methods (including ARK3), implicit Euler, trapezoidal, and
ROS2 support this path. BDF2 still requires fixed stepping. SDIRK2's nonlinear
diagnostics retain eager replay under `"auto"`; forced `"scan"` raises an
error. Dense operator factories and Jacobian callbacks must handle traced
scalar times and step sizes using array operations.

For example, record a nominal mesh eagerly, then freeze it during
differentiation:

```python
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np

from op_engine import CoreSolver, ModelCore
from op_engine.core_solver import RunConfig
from op_engine.model_core import ModelCoreOptions

output_times = np.asarray([0.0, 1.0])
nominal_solver = CoreSolver(ModelCore(1, 1, output_times))
nominal_solver.core.set_initial_state(np.ones((1, 1)))
adaptive_config = RunConfig(method="dopri5", adaptive=True)
nominal_solver.run(lambda t, y: -0.3 * y, config=adaptive_config)
schedule = nominal_solver.last_adaptive_schedule
replay_config = replace(
    adaptive_config, replay_loop="scan", replay_checkpoint=True
)


def loss(rate):
    core = ModelCore(
        1, 1, output_times, options=ModelCoreOptions(dtype=np.float32)
    )
    core.set_initial_state(jnp.ones((1, 1), dtype=jnp.float32))
    CoreSolver(core).replay_adaptive_schedule(
        lambda t, y: rate * y, schedule, config=replay_config
    )
    return jnp.sum(core.get_current_state() ** 2)


hessian = jax.jit(jax.hessian(loss))(jnp.asarray(-0.3))
```

`op_engine.loop_ops.LoopAdapter` separates iteration from numerical stages.
`register_loop_adapter(namespace_name, adapter)` accepts an optional backend's
`scan(body, initial, inputs)` and checkpoint operations, plus an optional
functional `update(buffer, index, value)` row write that lets fixed scans keep
only the requested output rows. The namespace name is
the module's `__name__`, as returned by `op_engine.array_namespace(state)`.
JAX is imported lazily only for its own namespace; namespaces without an
adapter fall back to eager replay under `"auto"`. A forced scan or checkpoint
request fails clearly when the selected adapter cannot provide it.

The optional flepimop2 provider also consumes the functional kernels and
defaults explicit JAX replay to its compact scan driver.
Native PyTree inputs use the same namespace discovery as the core, including
Torch tensors and CuPy arrays. Provider result formatting creates the time
column with the history's dtype and device, without moving the history to the
host. NumPy compatibility namespaces retain the seeded NumPy stochastic sampler
conveniences. Required CPU checks cover NumPy, JAX and Torch; optional CUDA
regressions need actual suitable hardware and do not run in CPU CI.

A provider `PreparedExecution` records the array namespace of its prepare-time
samples, because the namespace selects the solver path (NumPy: eager stepping
loop; JAX: compact scan). An executor prepared with NumPy arrays accepts JAX
arrays only inside a JAX transformation (`jax.jit`, `jax.grad`, `jax.vmap`).
An eager call with JAX arrays raises a `ValueError` naming the entries; call
inside `jax.jit` or prepare with JAX arrays. Eager JAX arrays are deliberately
not converted, since that would retrace the scan on every call. See the
[provider README](https://github.com/ACCIDDA/op_engine/tree/main/flepimop2-op_engine#numpy-prepared-executors-and-jax-arrays).

Run `uv run python scripts/benchmark_replay.py` to measure gradients,
Hessians, and reverse-over-reverse at 8, 64, and 160 steps for Dormand--Prince
and ROS2. Each case runs in a fresh CPU process and reports tracing,
compilation, execution, process peak RSS, and XLA buffer requirements as JSON.
RSS includes backend startup; XLA temporary buffers still scale with the
saved step states, even though the traced graph stays fixed in size. Add
`--loops scan unroll --steps 8 16` for a bounded comparison with eager replay;
`--no-checkpoint` compares storage strategies and `--timeout` limits each case.

## Public functional steps and external loops

`CoreSolver.fixed_explicit_step(rhs_func, *, method, t, dt, y,
first_stage=None)` is the supported public boundary for an external loop
driver. It returns `(y_next, fsal)` for `euler`, `heun`, `rk4`, or `dopri5`,
using the same numerical kernels as fixed-step `CoreSolver.run`. It reads the
solver's configured state shape for validation but does not update its
`ModelCore` state or history. Supply arrays with that shape and an RHS that
preserves their shape and namespace. `t` and `dt` can be traced backend
scalars; the method and state shape remain static.

For example, a non-provider JAX caller can compile a 160-step solve and
differentiate it twice using only public APIs:

```python
import jax
import jax.numpy as jnp
import numpy as np

from op_engine import CoreSolver, ModelCore

solver = CoreSolver(ModelCore(1, 1, np.asarray([0.0, 1.0])))
times = jnp.linspace(0.0, 1.0, 161)


def loss(rate):
    def rhs(t, y):
        return rate * y

    def advance(y, step):
        t, dt = step
        y_next, fsal = solver.fixed_explicit_step(
            rhs, method="dopri5", t=t, dt=dt, y=y
        )
        return y_next, None

    final, _ = jax.lax.scan(
        jax.checkpoint(advance),
        jnp.ones((1, 1)),
        (times[:-1], jnp.diff(times)),
    )
    return 0.5 * jnp.sum(final**2)


hessian = jax.jit(jax.hessian(loss))(jnp.asarray(-0.3))
reverse_over_reverse = jax.jit(
    jax.grad(lambda rate: jnp.sum(jax.grad(loss)(rate) ** 2))
)(jnp.asarray(-0.3))
```

`lax.scan` traces the step body once. `jax.checkpoint` lets reverse mode
recompute intermediate stage values rather than retaining all of them.
The example discards the optional FSAL derivative for a simple carry.
For Dormand--Prince, reuse that derivative as `first_stage` on the next step
to save one RHS evaluation. Take the first step outside the scan to obtain
an array-valued derivative, then scan the remaining steps with
`(y_next, fsal)` as the carry. A scan carry must retain its shape and structure;
starting with `None` and returning an array changes that structure. Other
explicit methods return `None`. Reuse is valid only while the next RHS
evaluation starts at the same time and state with the same model parameters.

An external driver can also flatten a recorded `AdaptiveStepSchedule` into
step start times and sizes. Heun and Dormand--Prince's fixed steps reproduce
their accepted adaptive updates. Euler and RK4's adaptive updates use two
half steps; an external fixed-step replay must split each recorded step in
two to reproduce those updates. In all cases, freeze the mesh during
differentiation and refresh it when the nominal solve changes.

Projects that require a compiled adaptive controller or other solver-specific
capabilities can provide those at an external plugin or provider boundary. A
specialized integration may return a complete trajectory and adopt it through
`ModelCore.apply_trajectory`; it does not need to add a backend-specific method
to `CoreSolver`.

This keeps optional packages such as Diffrax out of the core dependency and
method surfaces. The portable fixed-step methods and their differentiation
contract remain identical across conforming array namespaces.

An unknown start time moves the output times, which a frozen schedule cannot do.
[Fitting an unknown start time](fitted-origin.md) shows how to move fixed or recorded
steps with the origin, and defines outputs requested before it.

## Stochastic sampling boundary

`DirectSSASolver`, `AdaptiveTauLeapingSolver`, and `TauLeapingSolver` keep
reaction-channel arithmetic in the state array's namespace. Direct SSA injects
an `SSASampler`, fixed tau injects a `PoissonSampler`, and adaptive tau uses
both for exact critical events and noncritical firing counts. This is necessary
because the Array API does not define random-number generation and because
NumPy's stateful generator and JAX's explicit keys have intentionally different
semantics.
`NumpySSASampler` and `NumpyPoissonSampler` are provided as conveniences.
JAX users can construct fresh keys from the stable direct-SSA `draw_index` or
tau-leaping `step_index`.
Direct SSA's optional forcing schedule is static Python configuration. It
preserves the state namespace and uses fresh draw indices when a forcing
boundary invalidates a pending event; observation times retain that event.

The current safety checks and stochastic event loops are eager, so these
stochastic solvers are not JIT-compatible paths. Adaptive selection also reads
drift/variance reductions, critical classifications, and accept/reject results
back to Python. Moreover, categorical reaction events and integer Poisson
samples do not have an ordinary pathwise derivative. JAX remains useful for
eager array execution and for differentiating a deterministic version of the
same model, but `jax.grad` through a sampled trajectory is not part of this API
contract. Score-function, reparameterized, or other stochastic gradient
estimators should be implemented explicitly by an inference/provider layer
rather than implied by the array namespace.

## Native independent ensembles and wall time

The fixed explicit methods accept native state arrays with independent
replicates. The synthetic recipe in `benchmarks/native_ensemble.py` passes a
`(replicate, state)` array to `ModelCore`, labels those container axes, and
uses the existing shared RK4/Dormand-Prince implementation. NumPy and CPU Torch
use eager stepping; JAX uses the existing scan adapter. No per-backend method
is reimplemented. Tests check distinct per-lane rates against scalar runs and
analytic transfer balances. This fixed-step recipe uses no aggregate adaptive
error norm and does not implement independent adaptive controllers.

A small wall-time baseline uses fresh, serial subprocesses:

```shell
uv sync --dev --extra jax
uv pip install 'torch>=2.6' --index-url https://download.pytorch.org/whl/cpu
uv run --no-sync python -m scripts.benchmark_native_ensemble \
  --backends numpy jax torch --sizes 1 16 --methods dopri5 \
  --repeats 3 --timeout 120 --require-success --output /tmp/ensemble-cpu.jsonl
```

Each row records float64 shape, method, driver, actual fixed internal-step count,
backend/device/runtime/source identity, separate backend/array setup, JAX
lowering and compilation, synchronized first/warm solves, explicit validation
copy, synchronized observation-input setup and first observation/moment
reduction. Backend import time is incremental after NumPy/core fixture imports;
the worker total includes those earlier imports. `subprocess_wall_seconds`
also includes interpreter startup, fixture import, validation and metadata
reporting; it is not pure solver time. Use a frozen checkout and do not edit
source during measurement. Development smoke rows do not establish performance
on a later source revision. Rates and initial states are
runtime inputs to the compiled solve. Peak RSS is a whole-worker high-water
mark, not live solver or GPU memory. Observation moments are an ordinary
floating engineering reduction, not an exact statistical certificate. The
output path must be new. Failures retain diagnostics; timeout rows are censored
and have no measured timing result. There are no timing thresholds in CI.

CuPy is an explicit optional `--backends cupy` case requiring a working CUDA
installation/device; absent hardware is an error, not successful evidence. The
worker initializes CUDA in its fresh process and synchronizes timed boundaries.
Eager execution does **not** make initialized CUDA safe across `fork`: never
initialize it in a parent and then fork workers. Use fresh processes or an
explicit spawn-based application lifecycle. This recipe does not qualify GPU
throughput, independent live adaptivity, frozen schedules for new draws, or a
particular consumer's accuracy tolerance. See the existing hierarchical and
replay harnesses for generated-RHS comparisons, coupled models and derivatives;
keep comparisons of different stepping tasks separately labelled.

The same driver can profile the current live adaptive host controller:

```shell
uv run --no-sync python -m scripts.benchmark_native_ensemble \
  --execution adaptive-profile --backends numpy jax torch --sizes 1 16 \
  --methods rk4 dopri5 --repeats 3 --timeout 120 --require-success \
  --output /tmp/adaptive-controller-cpu.jsonl
```

This is a separate task from fixed stepping: one global RMS error norm and a
shared adaptive clock operate on the whole state. It is not an independent
adaptive controller per lane. Each fresh run keeps the current method's
embedded/doubling error estimate, stage reuse, tolerances and accept/reject
logic; the harness does not substitute another controller or solver.
Unprofiled first/warm solve timings are separate from one cProfile repetition.
Retain the actual accepted schedule and attempted/accepted/rejected counts.
Selected Python residence times cover step attempts, RHS calls, scaled norms,
step proposals and scalar `item` calls. They overlap and must not be added as
independent costs; asynchronous work can be charged at a later synchronization.
`item` includes NumPy and native backend scalars, not just device transfers.
The profile is CPU-only and does not establish the cost on a particular GPU.
Use this evidence before selecting a compiled controller; neither this profile
nor fixed replay implements independent live clocks or qualifies GPU speed.

### Small heterogeneous adaptive batches

Run `python -m benchmarks.heterogeneous_adaptive --directory NEW` for a
manufactured NumPy CPU comparison of four transfer trajectories with rates
0.05, 0.5, 5 and 50. The same DOPRI5 method, output grid and tolerances are used
for one shared batch, two-lane chunks and individual schedules. Each path is
checked against the analytic solution and SciPy DOP853; reversed order and
three executions retain every group, including deliberately limited attempts.
Output agreement has a declared absolute tolerance; different shared norms
need not produce identical meshes or floating-point trajectories.

Each attempt records group membership, status, setup and execution time,
actual NumPy RHS callback calls, lane evaluations and the completed schedule's
accepted steps. A shared-clock refusal leaves the entire group unresolved.
Partial accepted/rejected-step counts are unavailable through the public
schedule after refusal and remain unknown. Recognized step-budget, rejection
and step-underflow errors are recorded; unrelated RuntimeError faults propagate.
This recipe uses a narrow exact-message compatibility boundary, not a general
public numerical-exception API. It does not change solver behavior.

The first execution and the two subsequent executions are labelled separately
in the raw records; NumPy eager execution has no compilation phase. Costs are
measured per group, not charged repeatedly per lane. The independent reference,
validation and reporting costs lie outside the recorded solver setup/execution
phases. Timings have no pass threshold and do not establish a speedup for an
applied model. This fixture adds no compiled controller, GPU profile or claim
about adaptive-program derivatives. Use the existing fixed/replay compilation
benchmark for those execution paths. Provider independent-block schedules and
length bucketing remain the existing option for proven compiler block layouts;
this standalone recipe does not infer such a layout from arbitrary arrays.
