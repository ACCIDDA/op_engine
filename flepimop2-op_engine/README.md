# flepimop2-op_engine

[![Core/provider CI](https://github.com/ACCIDDA/op_engine/actions/workflows/ci.yaml/badge.svg?branch=main)](https://github.com/ACCIDDA/op_engine/actions/workflows/ci.yaml)
[![Provider PyPI](https://img.shields.io/pypi/v/flepimop2-op-engine)](https://pypi.org/project/flepimop2-op-engine/)
[![Docs](https://img.shields.io/badge/docs-provider-blue)](https://accidda.github.io/op_engine/dev/)
[![License: GPL-3.0-or-later](https://img.shields.io/badge/license-GPL--3.0--or--later-blue)](https://github.com/ACCIDDA/op_engine/blob/main/flepimop2-op_engine/LICENSE)

Provider release metadata select `0.11.0` and require `op-engine==0.11.0`.
Check the [distribution history](https://pypi.org/project/flepimop2-op-engine/)
for publication availability; matching source versions alone do not establish it. Use
[release documentation](https://accidda.github.io/op_engine/latest/) for the
published pair; development links below can describe newer source interfaces.


Provider-specific release notes are maintained in the
[provider changelog](https://github.com/ACCIDDA/op_engine/blob/main/flepimop2-op_engine/CHANGELOG.md).
Core `op-engine` releases have an independent lifecycle and do not publish this
provider.

The provider connects structured PDE/field and nonlocal operators, compartmental
dynamics and reaction networks to the numerical core. Model geometry and
discretization, deterministic/stochastic partitioning and backend qualification
remain explicit contracts; see the [model-class map](https://accidda.github.io/op_engine/dev/guides/capabilities/).

Provider package that adapts `op_engine` to `flepimop2`.

| Example question | Where to look | Interpretation |
| --- | --- | --- |
| What happened in independent stochastic replicates? | [SSA observations and firing table](https://accidda.github.io/op_engine/latest/guides/replicate-ssa/#read-a-two-replicate-simulation) | Direct NumPy core example; campaign configuration is separate. |
| How does splitting affect a spatial numerical result? | [Chemostat comparison](https://accidda.github.io/op_engine/latest/guides/chemostat-pde/) | Reproduce the stated model, mesh and error reference. |
| Which state/backend combinations are qualified? | [Qualification matrix](https://accidda.github.io/op_engine/latest/guides/backend-qualification/) | Evidence is specific to each method, layout and backend. |

Provider version `0.11.0` requires `op-engine==0.11.0`.
The historical provider `0.10.0` pins `op-engine==0.10.0`. Core and provider
publication remain separate; install the exactly matched pair.

The [published-floor campaign walkthrough](https://accidda.github.io/op_system/dev/guides/provider-campaign/)
shows YAML module resolution, complete parameter requests, binding, execution and
independent NumPy trajectory checks with system/provider 0.12.0. Its scalar
NumPy control does not qualify newer native-array broker contracts.
For development from source, run from the repository root:

```bash
just provider-sync
```

The development environment also supplies optional `op_system` integration.
Published FlepiMoP `0.3.0` and the pinned source revision are qualified separately.
The newer simulator array-broker interface and native Torch `ParameterValue`
handling require the newer framework implementation; the minimum dependency does
not establish those contracts. Coordinate its release before using an entirely
PyPI-installed stack for those paths. See the repository's provider release guide
for the compatibility checks and publication gate.

For systems supplied by `flepimop2-op_system`, the provider consumes the
compiled `state_names`, `initial_state`, and `axis_labels` options to assemble
the flat solver state. Scalar seeds may be shared by multiple state cells, and
shaped seeds are selected by their named coordinates. Resolved
`ParameterValue` payloads are unwrapped and bound to the system once before
integration; wrappers are not forwarded through every right-hand-side
evaluation.

The numerical array namespace is selected from the initial state rather than
from an engine configuration flag. Initial-state assembly, right-hand-side
evaluation, `ModelCore` history, and the returned `(time, state...)` array stay
in that namespace. Evaluation times remain NumPy arrays because they are static
solver structure. An `op_system` stepper converts bound parameter values into
the state namespace when it evaluates the RHS, so a JAX state can safely consume
static NumPy parameters without moving the evolving state back to the host.

The `just provider-sync` source-development environment installs the JAX runtime
used for portable fixed-step JIT and differentiation. The
`flepimop2-op-engine[jax]` extra installs that optional runtime alongside
the selected provider version.

Diffrax is not required for JAX differentiation of fixed-step Euler, Heun, RK4,
Dormand--Prince 5(4), or dense IMEX/implicit methods. Fixed-step explicit JAX
trajectories use one `jax.lax.scan` by default, so the traced program does not grow with
the number of output times. Fixed flat-state Dormand--Prince computes only the
high-order solution, reuses its FSAL stage, and carries storage for requested
outputs rather than returning every hidden step from the scan. RK4 retains its
smaller, compile-sensitive complete-tail scan; method choice therefore remains
an explicit accuracy/compile tradeoff. Neither policy promises constant-memory
reverse-mode differentiation; JAX's transformations and the checkpoint policy
govern gradient residual storage. Typed dense operator descriptors are compiled
in the evolving state's namespace, so descriptor parameters remain traceable
too. Explicit methods apply those descriptors as
additive drift at every Runge--Kutta stage for flat, PyTree, and block state
layouts; the structured paths use small axis-local matrices rather than a
dense full-state operator.
The compiler supports row-source axis-kernel generators, conservative
jump-integral matrices with declared direction and continuous-axis target
quadrature, and first-order upwind advection and centered finite-volume
diffusion on uniform or monotone non-uniform cell-center axes,
including dynamic rates, kernels, signed velocities, and diffusion coefficients.
Non-uniform advection and no-flux diffusion are conservative under
the inferred cell widths, apart from advective outflow at an absorbing boundary.
Transported states are densities per unit coordinate. Divide a boundary influx
(amount per time) by the first cell's full width. End-cell widths are twice the
trapezoidal end weights of op_system's `integrate_over`, so the two totals
differ by half the mass in each end cell; see the
[grid geometry notes](https://accidda.github.io/op_engine/dev/guides/solver-methods/).
Non-uniform periodic operators require more
domain geometry than axis centers provide and are rejected explicitly.
The NumPy path applies op_system's value-dependent generator and jump-kernel
validation plus eager scalar checks. A traced non-NumPy path can validate shapes
and static layout only; producers are responsible for maintaining generator,
jump-kernel, finiteness, and non-negative diffusion-coefficient invariants in
dynamic parameter values.

Solver settings belong under `config`. A misspelled setting or `operators` stage there, or a solver
setting written beside `config`, has no effect and gives an
`UnknownSettingWarning`. A later release will reject it.

For explicit methods, `fixed_max_step` separates integration accuracy from the
requested output grid while retaining that compact scan:

```yaml
engine:
  module: flepimop2.engine.op_engine
  state_change: flow
  config:
    method: rk4
    fixed_max_step: 0.25
```

Each output interval is partitioned into bounded internal steps, including a
final remainder, but the returned trajectory contains only requested output
times. The setting is mutually exclusive with `adaptive: true` and does not
apply to stochastic mode (`tau_max_step` controls fixed tau-leaping).

Fixed deterministic solves can select their loop explicitly:

```yaml
config:
  method: rk4
  fixed_max_step: 0.25
  fixed_loop: scan
  fixed_scan_checkpoint: true
```

Omitting `fixed_loop` (or setting it to `null`) preserves existing behavior:
JAX uses the provider's specialized scans and other namespaces retain eager
execution. Explicit `auto` selects that same namespace-dependent behavior;
`scan` requires JAX state arrays, and `unroll` selects the Python stepping loop,
which is unrolled when traced by JAX. Selection applies to ordinary and prepared
flat, PyTree and block solves; block execution still requires JAX. Output times,
substep bounds, forcing breakpoints and layouts must be static under JIT.

Implicit and IMEX methods run unrolled unless `fixed_loop: scan` or `auto` is set.
With JAX arrays, either setting compiles one step instead of every step, so
compile time no longer grows with the number of output times. `scan` requires JAX
state arrays for these methods too.

`fixed_scan_checkpoint: true` rematerializes the scan body during reverse-mode
differentiation and requires explicit `fixed_loop: scan`. It can trade residual
storage for recomputation; measure actual memory for the workload. It forwards
the core's boolean `RunConfig.fixed_checkpoint`. The provider's existing
`fixed_checkpoint: none|step|chunk` is a separate DOPRI5 policy, described below;
the two checkpoint controls cannot be combined. Non-default legacy checkpointing
also conflicts with explicit `unroll`. Unavailable forced scans fail rather than
silently changing the requested driver. Configs containing a previously ignored
extra `fixed_loop` entry now select that driver; compare results before adopting
the new implementation in an existing workflow.

Configuration JSON round-trips preserve the unbounded default `dt_max` as the
string `"Infinity"`; loading restores its floating-point meaning.

Long reverse-mode DOPRI5 solves can opt into step or chunk rematerialization:

```yaml
engine:
  module: flepimop2.engine.op_engine
  state_change: flow
  config:
    method: dopri5
    fixed_max_step: 0.05
    fixed_checkpoint: chunk
    checkpoint_chunk_size: 32
```

`step` stores the least step-local residual state and recomputes each numerical
step during the backward pass. `chunk` rematerializes bounded groups of internal
steps and can trade more residual storage for less recomputation. These policies
currently target deterministic, flat-state, fixed DOPRI5 JAX execution; eager
NumPy execution is unchanged.

### Prepared execution

Repeated inference calls with the same model structure can prepare the provider
once while keeping initial-state and parameter arrays dynamic:

Contextual recipe: supply the model, state and other named objects from the
surrounding workflow. This fragment is not a standalone program.

```python
prepared = engine.prepare(
    system,
    times,
    sample_initial_state,
    sample_params,
    model_state=model_state,
)

def final_state(rate, initial):
    trajectory = prepared(
        {"x0": initial},
        {"rate": rate},
    )
    return trajectory[-1, 1]

compiled = jax.jit(jax.value_and_grad(final_state, argnums=(0, 1)))
```

Sample contents do not enter the cache key. They establish the mapping names,
shapes, dtypes, and array namespaces that later calls must preserve. The key
also includes system identity and structural metadata, method and configuration,
the output and internal-step grid, state ordering, and any frozen adaptive
schedule. Calling `prepare` again with the same structure returns the same
`PreparedExecution`; changed values alone do not cause a miss.

`prepared.run(initial_state, params)` accepts ordinary `ParameterValue`
mappings. Calling `prepared(raw_initial_state, raw_params)` accepts raw array
mappings and is the boundary intended for caller-owned JAX JIT, AOT, and
automatic differentiation. The provider does not hide compilation in either
path.

Prepared objects deliberately snapshot their numerical configuration and output
grid. If mutable system internals change, call `engine.clear_prepared_cache()`
and prepare again. The prepared path supports deterministic flat, PyTree, and block-state
Euler, Heun, RK4, and Dormand--Prince fixed stepping or replay of an already
discovered adaptive schedule. Structured prepared plans retain typed explicit
operators; the flat prepared path still rejects them because it has no
structured operator template. Stochastic/hybrid execution, implicit/IMEX
methods, and adaptive discovery remain on the ordinary provider path rather
than silently falling back. A `PreparedExecution` can be passed directly to
`jax.jit`; during tracing, its contract accounts for JAX canonicalizing dynamic
NumPy inputs and disabled-x64 dtypes into the effective JAX namespace.

#### NumPy-prepared executors and JAX arrays

The array namespace seen at prepare time is part of the contract. With omitted
or automatic fixed-loop selection, NumPy arrays run an eager Python stepping
loop and JAX arrays run the compact `lax.scan` driver. Explicit loop controls
also apply after preparation. An executor prepared with NumPy
arrays therefore accepts JAX arrays only inside a JAX transformation
(`jax.jit`, `jax.grad`, `jax.vmap`), where tracers are canonicalized into the
JAX path. Called eagerly with JAX arrays, it raises a `ValueError` that names
the offending entries. Either call it inside `jax.jit` or prepare it with JAX
arrays of the same shapes and dtypes. This also applies to code that traces a
model eagerly (for example NumPyro initialization): wrap the prepared solve in
`jax.jit`, or prepare with JAX samples. Eager JAX arrays are not converted
automatically, because that would retrace the scan on every call and silently
change dtype semantics.

### Structured and block state execution

The default `state_layout: flat` remains the compatibility path. An op_system
model that publishes `pytree_stepper_fn` and `template_shapes` can instead keep
each state template as its natural N-dimensional leaf throughout explicit
fixed-step integration:

```yaml
engine:
  module: flepimop2.engine.op_engine
  state_change: flow
  config:
    method: rk4
    fixed_max_step: 0.25
    state_layout: pytree
```

For a model whose op_system spec declares a separable `factorize_axes` entry,
`state_layout: block` consumes the published block stepper and axis positions.
With JAX arrays it applies `vmap` to the complete fixed-step solve while the
time integration remains one compact `lax.scan` shared across all blocks:

```yaml
config:
  method: rk4
  state_layout: block
  block_axis: loc
```

PyTree execution is array-namespace polymorphic; block execution currently
requires JAX because it relies on `vmap`. Both layouts use op_engine's own
validated Euler, Heun, RK4, and Dormand--Prince coefficients. Diffrax is not an
execution dependency. The default explicit adaptive policy discovers one
conservative shared schedule from the full state; PyTree replay consumes that
schedule directly, while block replay vmaps it across the selected axis.
Opt-in `block_schedule: independent` discovers each proven block separately.
`block_batching: length` groups exactly equal accepted lengths without padded
ODE steps; `serial` replays one block per batch. `block_batch_size` limits the
size of independent batches. Each member retains its own mesh, context and
array-valued replay evidence, including through prepared execution. See the
[independent schedule guide](https://accidda.github.io/op_engine/dev/guides/independent-block-schedules/) for
configuration, freshness checks, memory and compilation costs. Until
flepimop2 defines a structured engine-result contract, the provider flattens
only the completed history at its public `(time, state...)` result boundary.
Structured layouts intentionally reject IMEX/implicit, hybrid, stochastic, and
missing-metadata combinations instead of silently falling back to the flat path.
The public flat history is returned through Flepimop2's `Array` contract in
the originating NumPy or JAX namespace; the provider does not coerce it to
NumPy at that boundary.

Run `uv run python benchmarks/structured_blocks.py` to compare compile time,
median runtime, host allocation peaks, and device peak bytes (when reported by
the JAX backend) as the number of independent blocks grows. The script emits
CSV so scaling records can be retained alongside migration decisions. The
phase-separated fixed/adaptive, NumPy/JAX, gradient, SciPy, and optional
Diffrax matrix is documented in [`benchmarks/README.md`](https://github.com/ACCIDDA/op_engine/blob/main/flepimop2-op_engine/benchmarks/README.md).

The provider advertises every canonical `CoreSolver` method. Fully nonlinear
`sdirk2` reads its distinct full flattened Jacobian from
`system.option("rhs_jacobian")`; a custom backend-neutral `NonlinearSolver` may
be supplied through `system.option("nonlinear_solver")`, otherwise the portable
dense Newton solver is used. This is deliberately separate from the
operator-axis `system.option("jacobian")` consumed by linearly implicit and
Rosenbrock methods.

### Deterministic forcing boundaries

Explicit Euler/Heun/RK4/Dormand–Prince runs consume the union of configured
`forcing_breakpoints` and the system's published declarations, including
op_system's right-continuous `time_interpolation: previous` tables. Internal
steps land at each jump, with incoming/outgoing stage evaluations on the
appropriate side in the active precision. Output rows stay on `eval_times`.
The policy also applies to fixed/adaptive, flat/structured, prepared and frozen
replay execution. Replay records the union and rejects changes or crossing
meshes. Other deterministic methods reject nonempty declarations; hybrid
fixed-tau support is described below. Earlier deterministic paths ignored
producer metadata. See the core
[forcing guide](https://accidda.github.io/op_engine/dev/guides/solver-methods/#known-deterministic-forcing-jumps)
for cache, precision, functional-driver and differentiation limits.

### Adaptive schedule replay

Adaptive differentiation uses an explicit two-phase contract. First run the
controller and retain its accepted mesh. Explicit JAX inputs use a compiled,
bounded device-resident acceptance loop; other namespaces retain the portable
eager controller:

Contextual recipe: supply the model, state and other named objects from the
surrounding workflow. This fragment is not a standalone program.

```python
discovered = engine.run_adaptive(
    system,
    times,
    initial_state,
    params,
)
schedule = discovered.schedule
```

Then replay the frozen mesh through the ordinary provider entry point:

Contextual recipe: supply the model, state and other named objects from the
surrounding workflow. This fragment is not a standalone program.

```python
trajectory = engine.run(
    system,
    times,
    initial_state,
    params,
    adaptive_schedule=schedule,
)
```

Prepared adaptive Euler and RK4 execute the accepted two-half-step candidate
for each frozen duration, just like ordinary replay. Fixed prepared plans keep
their full-step updates. This corrects earlier flat prepared plans, which used
full steps for both modes; rediscover and validate accuracy independently when
reproducing results produced by those versions.

The replay uses the same portable core kernels and keeps accept/reject decisions
frozen, so it can be enclosed by `jax.jit` and `jax.grad`. Compact replay also
recomputes each step's embedded or step-doubling error estimate to diagnose
whether the frozen mesh remains accurate for the active parameter values. With
the default `adaptive_replay: auto`, fixed-mesh replay for an explicit method
and JAX state is one compact `lax.scan`; other namespaces and methods retain the
portable core replay. `adaptive_replay: unrolled` preserves the prior explicit
JAX trace for comparison, while `adaptive_replay: compact` requires the
supported JAX explicit path rather than silently falling back.

Long reverse-mode computations can rematerialize each explicit step instead of
retaining its intermediates:

```yaml
config:
  method: dopri5
  adaptive: true
  adaptive_replay: compact
  replay_checkpoint: step
```

This checkpoint policy recomputes step operations during the backward pass;
`replay_checkpoint: chunk` plus `checkpoint_chunk_size` rematerializes bounded
accepted-step groups instead. Neither policy changes the accepted mesh or
numerical method. Fully nonlinear SDIRK2
replay intentionally remains on the existing path so its compiled-safe stage
diagnostics and post-execution `require_converged()` validation are preserved.

The schedule records and validates the solver method, output grid, adaptive
controller settings, state order/shape, parameter shapes, and structural system
metadata. op_system specs are included in that structural signature. Set an
explicit `schedule_tag` when a custom system has semantic model versions that
cannot be inferred from published metadata; a tag mismatch invalidates replay.
Parameter values are deliberately not hashed because replay must support
inference over dynamic values. Gradients remain conditional on the mesh, so
discover a fresh schedule after material parameter, tolerance, model, or
output-grid changes. A run launched through `Simulator` exposes its discovered
artifact as `engine.last_adaptive_schedule`.

Compact `run_adaptive(..., schedule=schedule)` results include array-valued
`replay_diagnostics`. By default, a replay is marked inaccurate when any scaled
local-error norm exceeds `replay_error_factor: 1.25`. Call
`result.require_accurate()` outside a JAX transform to raise
`AdaptiveScheduleAccuracyError` and trigger fresh discovery. Block execution
uses the maximum scaled cell error across the full state for its shared
schedule, or within each block for independent schedules. It aggregates
validation across every block; independent results also retain original-order
`block_replay_diagnostics`. Ordinary `engine.run()` remains
JIT/gradient-safe and returns only the trajectory; callers that need the
freshness decision should use `run_adaptive()` at an outer orchestration
boundary.

In addition to `rtol`, `atol`, and controller bounds, provider configuration
exposes `dt_init`, `max_reject`, and `max_steps`. `dt_init` sets the first step of
the run; without it the first step is estimated. The limits bound adaptive discovery
work per output interval. All are recorded in the replay artifact, so changing
one requires a fresh schedule.

`run_adaptive()` also returns nonlinear replay diagnostics. Call
`result.require_converged()` after compiled execution before accepting a result
whose method uses nonlinear stages; this is separate from explicit-mesh
`require_accurate()` validation.

Run `uv run python benchmarks/adaptive_replay.py` to compare eager discovery,
legacy unrolled replay, compact replay, and step-checkpointed replay as accepted
step counts grow. Its CSV records trace size, compile/runtime, Python host peaks,
and the compiled value-and-gradient executable's temporary-memory estimate.

## Stochastic reaction networks

Set `mode: stochastic` to execute every named reaction artifact published by
`system.option("reactions")` as a discrete process. The provider does not parse
raw transition configuration. It expands each typed reaction's source cells
into flat channels and compiles the associated transition, source-only,
pinned-axis, summed-axis, offset-axis, and routed-axis bookkeeping into one
stoichiometric matrix.

Pure stochastic mode runs only those reactions, so it refuses models whose
dynamics they do not cover. When the producer reports transitions without a
reaction artifact (`system.option("reaction_gaps")`), validation and
`run` fail and list each one by spec origin, selectors, and reason. An unnamed
or otherwise unrepresented transition is a coverage gap. Typed
operators are rejected for the same reason. Name the transitions to give them
reaction artifacts, or use `mode: hybrid`, which integrates everything outside
its jump partition deterministically. Producers that predate coverage records
are not checked.

Axis-less states take part like templated ones. A scalar S→I→R model
publishes one 0-d channel per transition. Mixed models can move units between
an axis-less state and a pinned cell or a whole template. Each reaction's
target is indexed with its own axis order (`to_full_axes`), which can differ
from the source's (`full_axes`).

Routing (`X[imm:i] -> X[imm:j]`) and target-only fan-out
(`I[age] -> X[age, imm:j]`) reactions expand into one
channel per source cell and target coordinate (`routed_axes`), named like
`wane[imm=0,to:imm=1]`. A waning generator therefore runs as discrete moves
between immunity bins; op_system gives the no-op diagonal zero propensity.

Three methods are available:

```yaml
engine:
  module: flepimop2.engine.op_engine
  state_change: flow
  config:
    mode: stochastic
    stochastic_method: tau-leaping  # also adaptive-tau-leaping, direct-ssa, thinning-ssa
    random_seed: 90210              # NumPy convenience path
    tau_max_step: 0.1               # fixed tau-leaping only
```

`tau-leaping` accepts `tau_max_step` and `stochastic_max_steps`.
All stochastic methods accept `forcing_breakpoints` in pure stochastic
mode. `direct-ssa` accepts `ssa_max_events`; its exact
interpretation requires propensities to remain constant in time between events
and declared forcing boundaries. All methods
preserve the usual `(time, state...)` provider trajectory and fail visibly on
invalid propensities, invalid random draws, or negative states. Populations are
never silently clipped.

For an explicitly piecewise-constant propensity producer, configure its forcing
changes independently of the requested observation times:

```yaml
engine:
  module: flepimop2.engine.op_engine
  state_change: flow
  config:
    mode: stochastic
    stochastic_method: direct-ssa
    random_seed: 90210
    forcing_breakpoints: [1.0, 2.0]
```

A pending direct-SSA or adaptive exact-fallback event at or beyond a breakpoint
is discarded and redrawn from the new rates; zero-rate intervals wait for a
future forcing change. Fixed and adaptive tau-leaps end at the next forcing
boundary and reevaluate the rates for the following leap. Adaptive retries
remain within the current forcing segment, and a critical event tied with its
end is discarded. These caps preserve the usual tau-leaping approximation;
state-dependent rates are still frozen during each leap. The producer
must return the new rates at each boundary and keep them constant between
boundaries while the state is unchanged for direct SSA and adaptive exact
fallback. Output times observe exact paths and also cap tau-leaps, so changing
the output grid may change a tau-leaping approximation.

Nonempty engine-config forcing schedules require `mode: stochastic` or
`mode: hybrid` with fixed tau-leaping and a fixed explicit residual method.
Forcing times must be finite real values in
strictly increasing order. JSON/YAML lists become immutable tuples; global
schedules may include times outside the run. An empty engine schedule adds no
extra boundaries. Forcing changes share the
whole-interval `stochastic_max_steps` guard for fixed and adaptive tau-leaping.

Pure stochastic runs and supported hybrid fixed-tau runs automatically consume
`system.option('forcing_breakpoints')` when a producer publishes it. The engine
validates that schedule and takes its sorted union with explicit engine
boundaries, removing overlaps. The combined
schedule is local to each run; the engine configuration stays unchanged when
the same engine is reused with another system. A producer without this option
retains the existing execution path. Observation times do not supply forcing
boundaries.

Select hold interpolation in the **system specification**. For example:

```yaml
kind: transitions
time_interpolation: previous
axes:
  - {name: group, coords: [a]}
  - {name: day, type: continuous, coords: [0.0, 0.5, 0.75]}
time_axis: day
state: ["A[group]", "B[group]"]
transitions:
  - name: transfer
    from: "A[group]"
    to: "B[group]"
    rate: "rate[day]"
    reactants: [{state: "A[group]", order: 1}]
```

The parameter producer supplies the full `rate[day]` table; its values are held
on each interval and clamp beyond the endpoints. The engine consumes the
declared changes at `0.5` and `0.75` without duplicating them in its config.
The development dependency pins include this producer change. Hold-table
support requires a producer containing it; the published minimum dependency
continues to support older producers for other execution paths.

Hybrid fixed-tau execution with a fixed explicit residual method unions producer and
configured forcing boundaries, then splits both phases at each boundary. Output
times remain unchanged and the fixed-tau step limit applies across all segments
of each output interval. Other hybrid methods reject nonempty schedules.
The provider resolves output and forcing times in the state precision, rejects
coordinates that collapse or lack a representable value between them, and
evaluates jumps on the outgoing side of a forcing change. Adaptive residual
methods are not supported with hybrid forcing.
Deterministic execution evaluates the producer's table using the ordinary
deterministic method and step controls.

`op_system` still defaults to linear interpolation. Linear tables publish no
forcing changes, and their time coordinates do not become engine boundaries.
Manually listing those coordinates does not make frozen-rate SSA exact for
smooth rates. Select bounded thinning for smooth time dependence with a valid
total-rate bound, as described below.

NumPy arrays use seeded `NumpyPoissonSampler`, `NumpySSASampler`, or
`NumpyThinningSampler` instances. Other namespaces inject a `poisson_sampler=`,
`ssa_sampler=`, or `thinning_sampler=` callable into
`run`. The callable must return arrays in the input namespace. Its integer
step/draw index is stable and run-global, including across hybrid subproblems,
so functional PRNG implementations can derive reproducible keys without
mutable state. This keeps JAX and other random libraries outside op_engine's
core dependency set.

`adaptive-tau-leaping` uses the bounded Cao--Gillespie--Petzold implementation
and accepts `stochastic_max_steps`, `tau_leap_tolerance`,
`tau_critical_threshold`, `tau_exact_fallback_multiplier`, and
`tau_max_retries`. It requires every selected op_system transition to declare
an explicit `reactants` list. This is intentionally stricter than fixed tau or
direct SSA: source/target changes cannot reveal catalytic reactants or
molecular multiplicity, and the provider never guesses them from a propensity
expression. A source-only zero-order reaction declares `reactants: []`.
Transitions generated by `chain:` and `coord_shift` declare the reactants
beyond their consumed source as `catalysts` instead (`entry.catalysts` and
`catalysts` on a chain; `catalysts: []` for a first-order shift). Validation
names every selected reaction that is still incomplete.

Adaptive tau uses both a Poisson sampler and an SSA sampler because critical
events and low-count fallbacks are exact. NumPy supplies both from
`random_seed`; other namespaces inject both callables. Its eager stochastic
trajectory is not a pathwise-differentiable computation. JAX still preserves
array placement and remains available for deterministic differentiation, but a
stochastic gradient estimator must be supplied explicitly above this layer.

### Renewal births and pinned age bins

Renewal models can sum fertility across living age bins and send each birth to
the youngest bin. The system must publish the corresponding named reaction
artifacts, including source and target axis metadata. The provider expands those
artifacts into discrete channels. Use compatible releases of op_system and its
provider as specified by the package dependencies.

This three-bin example has a living population `N` and an absorbing departure
counter `D`. A birth has no donor and declares `reactants: []`, even though its
rate depends on the living state. Fully pinned aging transitions move one
individual from the selected donor bin into its successor. The last bin is an
open-ended age tail.

```python
import numpy as np
from flepimop2.axis import ResolvedShape
from flepimop2.parameter.abc import ParameterValue
from flepimop2.system.op_system import OpSystemSystem
from flepimop2.typing import StateChangeEnum

from flepimop2.engine.op_engine import OpEngineEngineConfig, OpEngineFlepimop2Engine

transitions = [
    {
        "name": "renewal",
        "from": None,
        "to": "N[age=a0]",
        "rate": "sum_over(B[age:a] * N[age:a], age=a)",
        "reactants": [],
    },
    {
        "name": "depart",
        "from": "N[age]",
        "to": "D[age]",
        "rate": "mu",
        "reactants": [{"state": "N[age]", "order": 1}],
    },
]
for age in range(2):
    source = f"N[age=a{age}]"
    transitions.append({
        "name": f"age_{age}",
        "from": source,
        "to": f"N[age=a{age + 1}]",
        "rate": "aging",
        "reactants": [{"state": source, "order": 1}],
    })
system = OpSystemSystem(spec={
    "kind": "transitions",
    "axes": [{"name": "age", "coords": ["a0", "a1", "a2"]}],
    "state": ["N[age]", "D[age]"],
    "transitions": transitions,
})
initial = {
    str(name): ParameterValue(np.asarray(value), ResolvedShape())
    for name, value in zip(
        system.option("state_names"), [10.0, 5.0, 5.0, 0.0, 0.0, 0.0], strict=True
    )
}
parameters = {
    "B": ParameterValue(np.full(3, 0.25), ResolvedShape(("age",), (3,))),
    "mu": ParameterValue(np.asarray(0.25), ResolvedShape()),
    "aging": ParameterValue(np.asarray(0.25), ResolvedShape()),
}
engine = OpEngineFlepimop2Engine(
    state_change=StateChangeEnum.FLOW,
    config=OpEngineEngineConfig(
        mode="stochastic", stochastic_method="direct-ssa", random_seed=178
    ),
)
history = engine.run(system, np.asarray([0.0, 0.25, 0.5, 1.0]), initial, parameters)
living_total = history[:, 1:4].sum(axis=1)
departures = history[:, 4:7].sum(axis=1)
```

The first result column is time; remaining columns follow `state_names`, here
the three `N` bins followed by the three `D` bins. Additional retained axes,
such as `group`, produce one renewal channel per group after reducing age;
births increment only that group's youngest bin and consume no donor.

With uniform fertility equal to departure rate `mu`, the living total `X` has
`E[X(t)] = X(0)` and `Var[X(t)] = 2 * mu * X(0) * t` for a fixed initial state.
For aging rate `g`, stationary living mean proportions are
`(1 - q, q * (1 - q), q**2)` with `q = g / (g + mu)`. The example starts at
those proportions, so its living bin means remain `(10, 5, 5)` across an
ensemble. Individual paths fluctuate and can become extinct. When every living
bin reaches zero, births stop; the nonzero `D` counter contributes no fertility.
Exclude `D` from living population metrics.

For equal finite-bin width `h`, an exponential-fitted rate
`g = mu / expm1(mu * h)` matches the bin integrals of `mu * exp(-mu * age)`.
The example uses `h = log(2) / mu`. Ordinary upwind aging `g = 1 / h` instead
has the geometric proportions above with its own value of `q`.

Removing the aging and departure transitions instead gives births-only growth.
For uniform fertility `b`, the total has `E[X(t)] = X(0) * exp(b * t)` and
`Var[X(t)] = X(0) * exp(b * t) * (exp(b * t) - 1)`; older bins stay unchanged.
These are ensemble expectations rather than requirements on each sampled path.

### Axis-wide aging chains

An op_system producer can declare a whole
aging chain with one axis-wide `coord_shift` entry. It publishes one reaction
per state template, rather than one pinned reaction per pair of bins. Its
`offsets` field names the shifted axis and step: a firing in bin `k` moves one
individual to bin `k + step`. The provider expands every source bin into its
own channel. When `k + step` leaves the axis, that channel only removes the
donor (`boundary: absorb`). Under `boundary: stay`, the producer gives those
bins zero propensity, so the last bin is an open-ended tail.

```python
import numpy as np
from flepimop2.axis import ResolvedShape
from flepimop2.parameter.abc import ParameterValue
from flepimop2.system.op_system import OpSystemSystem
from flepimop2.typing import StateChangeEnum

from flepimop2.engine.op_engine import OpEngineEngineConfig, OpEngineFlepimop2Engine

system = OpSystemSystem(spec={
    "kind": "transitions",
    "axes": [{"name": "age", "type": "ordinal", "coords": ["a0", "a1", "a2", "a3"]}],
    "state": ["S[age]"],
    "transitions": [
        {
            "name": "aging",
            "coord_shift": {"axis": "age", "step": 1, "boundary": "absorb"},
            "rate": "aging_rate[age]",
            "apply_to": ["S"],
        }
    ],
})
initial = {
    str(name): ParameterValue(np.asarray(value), ResolvedShape())
    for name, value in zip(
        system.option("state_names"), [20.0, 0.0, 0.0, 0.0], strict=True
    )
}
parameters = {
    "aging_rate": ParameterValue(np.full(4, 2.0), ResolvedShape(("age",), (4,))),
}
engine = OpEngineFlepimop2Engine(
    state_change=StateChangeEnum.FLOW,
    config=OpEngineEngineConfig(
        mode="stochastic", stochastic_method="direct-ssa", random_seed=180
    ),
)
history = engine.run(system, np.asarray([0.0, 0.5, 1.0, 2.0]), initial, parameters)
remaining = history[:, 1:].sum(axis=1)
```

With equal rate `r` for every bin, each individual independently occupies bin
`j` at time `t` with probability `exp(-r * t) * (r * t)**j / j!`. The time it
takes to leave a chain of `n` bins is Erlang(`n`, `r`), so `remaining` falls
in expectation by that distribution function. Under `stay`, the last bin
instead accumulates the Erlang(`n - 1`, `r`) probability and the total is
conserved on every path. Reaction artifacts from producers that predate
`offsets` compile exactly as before.

### Independent replicate SSA

For an op_system 0.8.0+ model with a certified replicate factorize axis, select:

```yaml
engine:
  module: op_engine
  state_change: flow
  config:
    mode: stochastic
    stochastic_method: replicate-direct-ssa
    replicate_axis: rep
    random_seed: 2026
```

The provider retains the ordinary flat `(time, full_state...)` result and restores
the compiler's original cell order. Execution uses a local network with independent
NumPy clocks. It consumes declared `previous` forcing automatically; time-varying
parameters must explicitly carry the replicate axis. Optional local forcing
schedules use `replicate_breakpoints` in current bank order. Runtime
`replicate_ids=` preserves stable identities across reordered/sharded banks;
`replicate_rng=` can supply a root SeedSequence or one native stream per replicate.
Flattened `ssa_sampler`/`poisson_sampler` injection is rejected for this mode.

Pass `firing_recorder=op_engine.FiringRecorder(...)` to `engine.run()` for a count
sidecar, without changing its trajectory return contract. Pure and hybrid
`direct-ssa`, `tau-leaping`, and `adaptive-tau-leaping` support the sidecar;
unsupported methods reject it. Tau counts are firings of the approximate leap
process, not exact continuous-time event counts. Channel indices refer to local
channels in replicate mode, with the replicate dimension separate.
Tau recording requires `op-engine>=0.10.0` for bulk firing-count support.
With an older installed core, ordinary unrecorded tau runs remain available,
and requesting tau recording fails early.
See the core [independent-bank guide](https://accidda.github.io/op_engine/dev/guides/replicate-ssa/) for exactness,
stream/version boundaries, shapes, tests and standalone measurements.

### Bounded thinning SSA

`thinning-ssa` is an exact method for time-dependent propensities in pure
stochastic mode. Use matching core/provider builds containing this feature.
The caller must supply a valid upper bound on the **total** propensity across
every expanded reaction channel and cell; the bound applies with the current
state held fixed. A zero instantaneous rate can become active later when the
bound is positive.

For example, a single source-only birth channel with rate `2 * t` over `[0, 1]`
has total bound `2`. Its system specification is:

```yaml
kind: transitions
axes: [{name: group, coords: [a]}]
state: ["X[group]"]
transitions:
  - name: birth
    from: null
    to: "X[group]"
    rate: "2 * t"
    reactants: []
```

Configure a constant bound independently of observation times:

```yaml
engine:
  module: flepimop2.engine.op_engine
  state_change: flow
  config:
    mode: stochastic
    stochastic_method: thinning-ssa
    thinning_rate_bound: 2.0
    thinning_max_candidates: 1000000
    random_seed: 173
```

For `N` such cells the constant bound is `2 * N`. A constant must bound every
state reached during the whole run, up to each forcing change or solve end.
It must be finite and non-negative. `thinning_max_candidates` counts all draws
throughout one run, including rejected candidates and candidates discarded
at forcing changes or bound expiry. Observations do not reset the guard.

For a bound that depends on time or state, leave `thinning_rate_bound` unset
and pass `rate_bound=` to `run`. It accepts a scalar or a callback with the
core `RateBoundFunction` contract. For the birth example above:

Contextual recipe: supply the model, state and other named objects from the
surrounding workflow. This fragment is not a standalone program.

```python
from op_engine import TotalRateBound


def birth_bound(time, state, limit):
    # state has shape (n_flat_state_cells, 1) in the producer's state order.
    # This example has one source-only channel for each state cell.
    return TotalRateBound(2 * limit * state.shape[0], limit)


# engine is configured for thinning-ssa without thinning_rate_bound.
trajectory = engine.run(
    system, times, initial_state, params, rate_bound=birth_bound,
)
```

The callback receives the native state array and a `limit` equal to the next
combined producer/explicit forcing boundary or solve endpoint. It returns
`TotalRateBound(rate, valid_until)` with `time < valid_until <= limit`, bounding
all rates on `[time, valid_until)`. Treat inputs as read-only. Accepted events
refresh the bound at the updated state; rejected candidates retain it. Zero
bounds advance without drawing and can resume at the next bound interval.
Supplying both configuration and run-time bounds raises an error.

Candidates tied with expiry or a forcing change are discarded; forcing is
right-continuous. Pending candidates survive observations, so adding output
times with unchanged solve endpoints preserves a seeded exact path. The core
checks bounds at interval starts and candidate times and raises on encountered
violations. These checks cannot certify a bound at unsampled times. See the
[core bound guide](https://github.com/ACCIDDA/op_engine/blob/main/docs/guides/bounded-thinning.md)
for endpoint and floating-point details.

Non-NumPy runs inject `thinning_sampler(bound_rate, draw_index)`, returning
`ThinningSample(waiting_time, uniform)` with real floating scalar arrays in
the state namespace. The wait must be finite and positive, exponentially
distributed at `bound_rate`; the independent uniform lies in `[0, 1)`.
Draw indices increase globally, including rejection and expiry. Candidate-time
rates determine both acceptance and the selected flattened channel.
Hybrid thinning and thinning inputs supplied to other methods are rejected.

## Hybrid execution

Set `mode: hybrid` and list `stochastic_reactions` to execute those complete
named reaction families as jumps. The provider subtracts their compiled mean
drift from the bound op_system RHS, leaves every unselected contribution in
`CoreSolver`, and applies deterministic-then-stochastic first-order Lie
splitting on each requested output interval by default:

```yaml
engine:
  module: flepimop2.engine.op_engine
  state_change: flow
  config:
    mode: hybrid
    method: heun
    stochastic_method: tau-leaping
    stochastic_reactions: [expose, import_case]
    tau_max_step: 0.05
```

Set `hybrid_split_order: jump-first` to apply the selected stochastic channels
before the deterministic residual on each output interval. Both orders are
first-order split approximations: changing order or output intervals can change
the trajectory and random path. `tau_max_step` substeps only the stochastic
phase; it does not introduce additional residual/jump split boundaries. In
supported hybrid fixed-tau runs, declared forcing changes introduce split
boundaries, with one-sided residual stages at the discontinuity. The order is
hybrid-only and the default `drift-first` preserves prior behavior.

For hybrid `direct-ssa`, `tau-leaping`, or `adaptive-tau-leaping`, an optional
`FiringRecorder` records accepted jumps
from the selected reaction partition in each requested output interval. Its
counts have shape `(n_times - 1, n_selected_channels, 1)` and its cumulative
array includes the initial zero. Indices refer to the expanded selected network,
not the complete system; deterministic residual flows are not counted. The
recorder uses host-side NumPy counters, does not consume random draws, and is
reset on each run. Recording does not make the deterministic/stochastic
splitting or tau-leaping an exact continuous-time
simulation.

Reaction selection is by the typed artifact's parent name and includes all of
its expanded axis cells. Unknown or duplicate names fail validation. Methods
that require a full-system Jacobian are not allowed in hybrid mode: subtracting
selected mean drift changes that Jacobian, and op_system does not currently
publish the selected propensity derivatives needed to correct it. Use an
explicit or IMEX deterministic method. Exact-SSA waits are resampled at each
split boundary because the deterministic residual has just changed the state
and therefore the hazards.

For fractional hybrid states, `tau_negative_policy: fractional_clip` explicitly
caps fixed-tau departures at their available source. It requires a core build
with the corresponding policy and rejects competing, multi-unit or multisource
channels. Source-only reactions are unaffected. Clipping changes the firing
distribution, can create fractional departures and is not an exact stochastic
process; qualify the numerical and scientific implications for the application.
The default `raise` policy preserves strict negative-population failure.
Published cores without the new option continue to support the strict default;
opting into clipping against one fails with an explicit compatibility error.

The deterministic residual remains compatible with the ordinary JAX
differentiation path. A trajectory containing sampled Poisson or categorical
events is eager and discrete, however, and does not have ordinary pathwise
gradients. Gradient estimators for stochastic expectations belong above this
engine boundary rather than being implied by a JAX array result.

The [contributor guide](https://github.com/ACCIDDA/op_engine/blob/main/CONTRIBUTING.md)
covers core/provider setup and submission checks. The distributions have
independent release lifecycles. Each published provider release depends on the
exact matching `op-engine` version, so provider publication may lag core
publication. Its source grant is GPL version 3 or any later version, while the
core is MIT. See the [shared citation](https://github.com/ACCIDDA/op_engine/blob/main/CITATION.cff)
and [archive plan](https://github.com/ACCIDDA/op_engine/blob/main/docs/development/citation-and-archiving.md).
