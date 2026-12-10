# Accurate states can have inaccurate gradients

An adaptive solver usually chooses steps by estimating state error. A parameter
can leave the nominal state unchanged while changing its derivative strongly.
State accuracy, agreement between automatic differentiation modes and solver
success therefore answer different questions.

Consider the positive two-state system

\[
\dot x=a x-xy,\qquad \dot y=-a y+xy,\qquad (x(0),y(0))=(1,1).
\]

At `a=1`, the state is constant. Its sensitivities to `a` are nevertheless
`sin(t)+1-cos(t)` and `1-cos(t)-sin(t)`. A state-controlled DOPRI5 solve accepts
one step over `[0,10]`. Forward and reverse differentiation agree, but the
sensitivity error is about 1,975. That agreement verifies neither the continuous
sensitivity nor a useful derivative for inference.

![State and sensitivity errors for all five retained controls](../assets/equilibrium-errors.svg)

The left panel shows exact zero errors on a linear axis. The right panel uses
a symmetric log scale with a zero lower bound, without replacing zero by an
invented positive error. The right panel retains the
adverse coarse result. [All five rows](../assets/equilibrium-control/rows.json)
and their [runtime/source plan](../assets/equilibrium-control/plan.json) accompany
the figure. This is a bounded CPU float64 control, not an application benchmark.

## Choose what the derivative means

| Path | Differentiated object | Necessary accuracy evidence |
| --- | --- | --- |
| Native adaptive solve | The selected native program with its adjoint/controller semantics | Independent sensitivity reference and refinement; successful state error control alone is insufficient |
| Explicit augmented sensitivity system | State and caller-declared variational equations, included in adaptive error control | Correct initial sensitivities, equations, scaling and independent reference |
| Frozen schedule | The discrete map on that fixed schedule | Refinement toward the desired solution sensitivity over the intended parameter range |

The augmented control in this example includes the analytic sensitivity equations
in the state being controlled. It passes independent analytic and SciPy DOP853
references. Frozen grids with 17, 65 and 129 points show refinement of their own
maps. None establishes a general adaptive-program differentiation guarantee.
A frozen grid discovered at one parameter also needs off-anchor checks.

## Reproduce the figure

Use development source containing these recipes, managed Python 3.12, the
`diffrax` extra and `op-system==0.12.0`. Retain the source commit alongside
`pip freeze`; package version alone does not identify a development checkout.

```sh
uv sync --dev --extra diffrax
uv pip install 'op-system==0.12.0'
JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  uv run --no-sync python -m benchmarks.compiled_adaptive --directory NEW
uv run --no-sync python -m benchmarks.plot_equilibrium NEW equilibrium-errors.svg
```

The solver recipe refuses an existing directory, saves its plan before callbacks,
and retains native states, derivatives, statuses and work counters before
assessment. Use a one-hour supervisor for the optional recipe; it is a small
five-case control, not a full hardware bank. The plot requires its complete
successful control receipt, including the intentionally inaccurate primal-only
result. Failure artifacts remain useful evidence and should not be discarded.

## Account for the whole cost

The [existing isolated CPU measurements](diffrax.md#representative-measurements)
separate setup, tracing/compilation, first execution, warm calls and memory for
state and derivative workloads. This five-case accuracy recipe is not a new
timing comparison. Choose a backend using complete costs under matched numerical
requirements and expected reuse; warm-call speed alone does not establish a
campaign speedup. Curvature grids remain candidate monitors needing off-anchor
and sensitivity checks, rather than an error-controlled default.

See the [Diffrax boundary](diffrax.md), [forward sensitivities](sensitivities.md),
[solver matrix](solver-methods.md) and [replay provenance](replay-provenance.md)
for the supported interfaces and their limits.
