# Optional compiled Diffrax terms

`op_engine.diffrax.compiled_diffrax_term` binds a current compiler RHS to a
caller-owned Diffrax `ODETerm`. The optional adapter keeps native JAX arrays and
runtime parameters. Diffrax owns numerical integration, output storage, the
controller, adjoint and result handling. Python, NumPy and the core solver do
not acquire a Diffrax or compiler runtime dependency.

Install the `diffrax` extra from the checkout containing this adapter. The
qualified producer is released `op-system==0.13.0`; the required CI installs
that exact distribution explicitly. Consumer plugins written against older compiler releases are design
references and need fresh qualification against the current fields and outputs.

```sh
python -m pip install '.[diffrax]'
python -m pip install 'op-system==0.13.0'
```

## Native input and output contract

| Surface | Qualified boundary |
| --- | --- |
| PyTree state, the default | Plain dict of native JAX arrays, keyed and shaped exactly as `compiled.template_shapes`; scalar templates use zero-dimensional leaves. Requires `pytree_eval_fn`. |
| Flat state | Select `state_layout="flat"`; shape `(len(compiled.state_names),)` in that expanded compiler ordering, using `eval_fn`. |
| Parameters | A plain dict passed as Diffrax `args`. Include scalar `param_names` **and** shaped parameters declared in metadata. Shaped leaves use declared axis sizes, including repeated axes. |
| Precision | Homogeneous float32 or float64 state and parameter leaves. Shapes, keys, namespace and output dtype are checked without host transfer or coercion. One exception: a model with tables may return float64 for a float32 state, because its table times are float64, and this output is converted to float32. Choose compatible native time precision in the solve. |
| RHS output | The same state structure, shapes and dtype; malformed producer output raises. |
| Time-varying tables | Pass each table in `args` with its time axis. An adaptive solve must stop at the table times; see [Time-varying tables](#time-varying-tables). |
| Unsupported contributions | Declared operators, history and impulses raise `NotImplementedError` before term construction. The caller declares any further smoothness assumptions. |
| Devices | Required CPU evidence below. GPU execution and additional device qualification remain on maintainer hold. |

The adapter snapshots static layout metadata and the selected compiler evaluator.
Build the term once and pass changed numeric values through `args` and `y0`.
Changed values with the same native shapes/dtypes keep the term identity; changed
models get distinct terms. Parameter values are not captured in static closures.
Module import leaves JAX precision, compilation-cache settings and backend
initialization to the caller. There is no module-global solve cache or override
dictionary. Term ownership and output retention remain explicit. JAX/Diffrax compiler caches
have their own lifetimes; dropping a term does not guarantee process-RSS release.

## Final-only solve and a parameter derivative

This example uses the compiler's scalar PyTree path and retains one requested
output. It preserves initial-state and parameter differentiation. Save policies
control returned arrays; checkpoints, compilation and stage work add separate
peak-memory costs.

```python
import diffrax as d
import jax
import jax.numpy as jnp
import numpy as np
from op_system import compile_spec
from op_engine.diffrax import compiled_diffrax_term

compiled = compile_spec({
    "kind": "expr", "state": ["x"], "equations": {"x": "-rate*x"}
})
term = compiled_diffrax_term(compiled)
dtype = jnp.float32
t0, t1, dt0 = (jnp.asarray(value, dtype=dtype) for value in (0.0, 1.0, 0.02))

def final_x(rate):
    solution = d.diffeqsolve(
        term, d.Dopri5(scan_kind="bounded"), t0=t0, t1=t1, dt0=dt0,
        y0={"x": jnp.asarray(2.0, dtype=dtype)}, args={"rate": rate},
        stepsize_controller=d.PIDController(rtol=1e-5, atol=1e-7),
        saveat=d.SaveAt(t1=True), adjoint=d.RecursiveCheckpointAdjoint(),
        max_steps=256, throw=True,
    )
    return solution.ys["x"][-1]

rate = jnp.asarray(0.7, dtype=dtype)
np.testing.assert_allclose(final_x(rate), 2*np.exp(-0.7), rtol=3e-5)
np.testing.assert_allclose(jax.grad(final_x)(rate), -2*np.exp(-0.7), rtol=3e-5)
```

For requested output times use explicit `SaveAt(ts=...)`. For measured output
reductions use an explicitly qualified Diffrax save callback. The factory does
not expand a reporting cadence, stack an unrequested state history or convert
solver failures into a statistical score. `throw=False` preserves Diffrax's
`solution.result`; the caller must inspect it before using the values. The
failure test exercises an actual step-limit failure with both throw policies.

For an unknown start time, pass it as a differentiable `t0` and clamp the save times
to it. [Fitting an unknown start time](fitted-origin.md) gives the convention for
outputs before the origin and a tested example.

## Time-varying tables

A parameter with a time axis is a table, and the compiled model interpolates it. Between
its times the right-hand side is smooth. At its times a linear table has a kink, and a
table with `time_interpolation: previous` has a jump. A solver that steps across them
loses its order, and its error estimate can miss a short pulse between two stages.
`compiled_forcing_times` gives these times in the form that `ClipStepSizeController` takes:

```python
from op_engine.diffrax import compiled_forcing_times

forced = compile_spec({
    "kind": "expr",
    "axes": [{"name": "time", "type": "continuous", "coords": [0.0, 1.0, 2.0]}],
    "time_interpolation": "previous",
    "state": ["x"],
    "equations": {"x": "-rate*x + dose[time]"},
})
forced_term = compiled_diffrax_term(forced)
controller = d.ClipStepSizeController(
    d.PIDController(rtol=1e-5, atol=1e-7),
    **compiled_forcing_times(forced, dtype=dtype),
)

def forced_x(dose):
    solution = d.diffeqsolve(
        forced_term, d.Dopri5(), t0=t0, t1=jnp.asarray(3.0, dtype=dtype), dt0=dt0,
        y0={"x": jnp.asarray(0.0, dtype=dtype)}, args={"rate": rate, "dose": dose},
        stepsize_controller=controller, max_steps=256,
    )
    return solution.ys["x"][-1]

dose = jnp.asarray([1.0, 0.0, 2.0], dtype=dtype)
pulse = (1 - np.exp(-0.7)) / 0.7  # effect of a unit dose during one time unit
np.testing.assert_allclose(
    jax.grad(forced_x)(dose), pulse * np.exp([-1.4, -0.7, 0.0]), rtol=3e-4
)
```

- `step_ts` holds the kinks: every time of a linear table, because the table is constant
  before its first and after its last time.
- `jump_ts` holds the jumps: every time of a held table except the first. The new value
  applies from the jump on, as in the op_engine drivers. Diffrax steps to the last
  floating-point number before the jump and continues after it, so a step between two
  jumps uses one value only.
- A solve that ends on a jump is different. Diffrax moves the end of its last step onto
  `t1`, and the last stages then use the new value. Many steps are rejected, the error can
  exceed the tolerance if the jump is large, and the new row gets a small false gradient. End at
  `jnp.nextafter(t1, -jnp.inf)` instead.
- In float32, `jump_ts` can be one floating-point number above the nearest float32: with
  x64 enabled, the model compares the time with the float64 table time. To start at a jump,
  take `t0` from `jump_ts`.
- Use the precision of `t0` and `t1` for `dtype`. Times that become equal in float32 are
  refused.

The table times are fixed when the model is compiled. They have no derivative. The caller
still owns the tolerances, `dt0`, `max_steps` and the save times, and must pass these times
to the controller: the term alone cannot stop a solver. `StepTo` has no such option. Put
`step_ts` or `jump_ts` into its mesh, and for each jump also the last time before it:

```python
jumps = compiled_forcing_times(forced, dtype=dtype)["jump_ts"]
before = jnp.where(
    jumps == 0, -jnp.finfo(dtype).tiny, jnp.nextafter(jumps, -jnp.inf)
)
mesh = jnp.sort(jnp.concatenate([
    jnp.asarray([0.0, 0.5, 1.5, 2.5, 3.0], dtype=dtype), jumps, before
]))
fixed = d.diffeqsolve(
    forced_term, d.Dopri5(), t0=mesh[0], t1=mesh[-1], dt0=None,
    y0={"x": jnp.asarray(0.0, dtype=dtype)}, args={"rate": rate, "dose": dose},
    stepsize_controller=d.StepTo(mesh),
)
np.testing.assert_allclose(fixed.ys["x"][-1], forced_x(dose), rtol=1e-4)
```

The special case at zero is needed because JAX treats the number just below zero as zero.

The tests compare values and gradients for table entries and the rate with a closed-form
solution for both kinds of tables, in float32 and float64 and for both state layouts. They
also cover `jit`, `vmap` over tables, agreement with the op_engine DOPRI5 driver, and order
five of a fixed mesh across the table times.

## Adjoint and mesh choices

[Diffrax's adjoint contracts](https://docs.kidger.site/diffrax/api/adjoints/) require
separate transform choices. `RecursiveCheckpointAdjoint` supports reverse-mode
through the numerical solve with checkpointing. Select `ForwardMode` for JVP or
`jacfwd`. The bounded `DirectAdjoint` configuration has separate fixed-mesh
float64 PyTree Hessian evidence. Higher derivatives of live adaptive methods,
third derivatives and every solver/adjoint combination are outside that claim.

Use `StepTo` and an identical accepted mesh for a numerical-method comparison.
A live PID solve is a different execution task; its accepted mesh and controller
cost must be reported separately. A recursive checkpoint adjoint differentiates
the numerical solution; it is not a continuous backsolve adjoint. Controller
choices, tolerances and step limits remain explicit
[Diffrax solve arguments](https://docs.kidger.site/diffrax/api/diffeqsolve/).
The factory does not accept or silently translate an OP Engine `RunConfig`.

## Required CPU evidence

The two dedicated hosted jobs require current JAX 0.12.0 / NumPy 2.5.4 /
array-api-compat 1.15.0 and minimum JAX 0.4.38 / NumPy 2.0.2 /
array-api-compat 1.12.0, both with Diffrax 0.7.2 and released op-system 0.13.0.
Run `python scripts/qualify_backend.py jax --diffrax`; 89 selected cases must
execute with zero skips. Baseline optional skips do not qualify this contract.
The base suite separately tests a fresh import with JAX, Diffrax and the compiler
blocked, including an actionable missing-extra error.

Closed-form reversible-transfer values and derivatives cover flat/PyTree,
float32/64, fixed and live adaptive values/reverse gradients, changed runtime
parameters and parameter-dependent initial states. Forward derivatives and
independent batches cover fixed and adaptive meshes. A mixed adaptive batch
retains each trajectory's success or step-limit refusal and native work counters;
it is never summarized after dropping the failed lane. Independent adaptive
decisions under `vmap` do not establish independent physical scheduling or a
throughput improvement. A fixed float64 PyTree Hessian has an
independent analytic reference. Different models with equal names/shapes remain
isolated; invalid shapes, keys, host arrays and dtypes fail explicitly. Current
compiler aliases, shaped rates and global reductions also match independently
written nonlinear cell balances. No application training/calibration or device
speedup follows from these synthetic contracts.

## State accuracy and sensitivity accuracy

The equilibrium control `x'=a*x-x*y`, `y'=-a*y+x*y`, initial `(1,1)` at
`a=1`, is intentionally adverse. Its nominal state is constant, but the
sensitivities are `sin(t)+1-cos(t)` and `1-cos(t)-sin(t)`. State-only error
control accepts a single DOPRI5 step over `[0,10]`; forward and reverse AD
agree on an inaccurate derivative. This is a retained numerical counterexample,
not a qualified derivative. [The differentiable differential-equations
review](https://epubs.siam.org/doi/full/10.1137/24M1669062) explains why primal
accuracy and sensitivity accuracy are separate requirements.

The executable recipe then uses the actual compiler term for a caller-declared
augmented state containing the analytic sensitivity equations. Native adaptive
control now includes those sensitivity states. It checks the resulting first
derivatives against the analytic solution and an independent SciPy DOP853
augmented reference. Separate frozen-grid refinements remain derivatives of
their respective numerical maps. No primal-only mesh is retroactively qualified,
and no automatic sensitivity controller, general model guarantee or new solver
wrapper is supplied.

```sh
JAX_PLATFORMS=cpu python -m benchmarks.compiled_adaptive --directory NEW
```

The recipe refuses existing output, records its complete plan before native
callbacks, saves raw state/derivative outputs and native statuses/work counters
before assessment, and retains the wrong coarse derivative. Native refusals/nonfinite states remain
failed controls with raw arrays and unavailable JSON diagnostics; later planned
cases continue. An injected native-refusal control checks this path. Both native AD
paths must succeed; forward/reverse agreement alone does not pass the augmented
accuracy control. The dedicated current/minimum CPU jobs retain these artifacts.
Its results supply no timing comparison; the existing isolated benchmark below
separates trajectory and derivative costs, compilation and warm execution.

## Representative measurements

The [complete receipt](../assets/compiled-diffrax-cpu/workers.json.gz) contains
88 serial fresh CPU workers: two shapes (1×1, 4×2), coupled/independent and
stiff/nonstiff regimes, native replay and handwritten/compiled Diffrax controls.
Eighty cases cover trajectories and reverse derivatives. Eight additional
small fixed nonstiff cases cover forward derivatives and Hessians. All passed
independent SciPy/refinement or derivative finite-difference checks; maximum
trajectory absolute error was 2.06e-9. Every worker used source commit
`9bf3be12b03f4628fba645d668be9ca3c344fe0a` with a clean tree. The receipt verifies
that its compiler checkout and the qualified public merge have identical Git trees.

The host was an Intel Core Ultra 7 265U, Python 3.12.14, with the current versions
listed above, one pinned logical CPU, single-threaded OMP/OpenBLAS/MKL and
persistent compilation caching disabled. Each condition has one fresh process
and five warm samples. These are descriptive engineering measurements, without
a statistical speedup, default-selection or application-adoption claim. Earlier
smoke rows remain separate. The [summary](../assets/compiled-diffrax-cpu/summary.json)
also records all dependency versions, accuracy limits and selected costs.

The coupled 4×2 nonstiff case has 16 states and 18 dynamic rate/initial-value
parameters. Fixed methods share the same 19 accepted steps; live PID uses 17.
Trace+compile excludes term/controller setup (0.30–0.34 s here). Cold first
execution, all warm samples and native/handwritten controls remain in the receipt.

| Execution | Task | Steps | Trace+compile (s) | Median warm (ms) | Worker peak RSS (MiB) |
| --- | --- | --- | --- | --- | --- |
| Fixed mesh | Trajectory | 19 | 0.686 | 0.039 | 308.2 |
| Fixed mesh | Reverse gradient | 19 | 2.360 | 0.079 | 351.7 |
| Live PID | Trajectory | 17 | 0.708 | 0.040 | 306.5 |
| Live PID | Reverse gradient | 17 | 2.623 | 0.090 | 352.8 |

Across all compiled cases worker peak RSS ranged from 302 to 611 MiB. These
peaks include imports, independent verification and auxiliary compilations;
they are not per-solve allocation or training-memory measurements. XLA argument,
output and temporary-buffer estimates are retained separately. Output shape,
adjoint choice, stiffness and compilation all affect memory.

To repeat, extract `reproduction_files` from the gzip JSON, install the recorded
CPU versions and compiler source into an isolated environment, and provide the
checkout containing this implementation:

```sh
/path/to/cpu-env/bin/python reproduce.py \
    --engine-checkout /path/to/op_engine --cpu 0 --output /path/to/new-results
```

Choose an available CPU. The coordinator reuses the existing isolated benchmark
worker and case protocol, writes each success/failure/timeout to its journal
and fails unless all 88 required conditions complete successfully.
