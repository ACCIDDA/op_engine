# Measure the lifecycle of heterogeneous replay

Can grouping independent trajectories reduce total CPU cost while preserving
each trajectory's own accepted mesh? This manufactured experiment compares
three orchestration policies over the existing public DOPRI5 step kernel.
It introduces no solver, controller or provider dependency.

## Model and frozen comparison

The two-state system has initial state `(1, 0)` and equations
`A' = -k A`, `B' = k A`. Its independent reference at time one is
`(exp(-k), 1-exp(-k))`. Sixteen original trajectory indices interleave rates
0.5, 5, 1 and 50, with four trajectories at each rate. Eager NumPy discovery
uses `rtol=1e-7`, `atol=1e-10`; every accepted mesh is retained separately.

| Policy | Grouping | Mesh handling |
| --- | --- | --- |
| Scalar | One lane per compiled call | Its own start times and step sizes |
| Chunks | At most two lanes of equal step count | Distinct per-lane arrays |
| Buckets | All lanes with exactly equal step count | Distinct per-lane arrays |

The driver composes `CoreSolver.fixed_explicit_step` with native JAX `scan`
and `vmap`, seeds the FSAL carry with the first step, and restores original
indices after grouping. There is no padding or shared replacement mesh.
The fixed schedule, state shape and method define each compiled program;
this is a conditional replay calculation, not differentiation of discovery.

## Read the measurements

![Accepted steps by original trajectory index and stacked lifecycle costs for scalar, chunked and bucketed replay.](../assets/replay-lifecycle/figure.svg)

The left panel exposes heterogeneous work before grouping. The right panel
adds lowering/compilation, input/return transfers, first measured execution
and one warm workload estimate. That warm estimate sums the median of three
synchronized measurements for each group. It is not a measured concurrent
campaign or an uncertainty interval. Discovery is shared across the three
comparisons and retained separately in the raw receipts.

--8<-- "docs/assets/replay-lifecycle/summary.txt"

All returned states must satisfy absolute error at most `2e-6` against both
the analytic solution and an independent SciPy DOP853 reference. The timing
table has no pass/fail speed threshold. Compilation can dominate this small
workload; use the recorded stage costs to assess a declared reuse count.

These are exploratory measurements in one shared process. JAX initialization
and compilation caches can affect policy order. They are not isolated cold
starts. Each group records compiler temporary-memory estimates and cumulative
Linux process peak RSS; RSS is not an incremental per-policy memory peak.
The campaign receipt includes setup, controls, validation and persistence
before its final write, with imports excluded. Group-stage sums omit those
shared costs. Neither the plot nor a lower warm time establishes a general
speedup or a preferred default.

## Refusals and changed parameters

A one-step discovery budget at rate 50 must refuse. Its reason and elapsed
cost remain in `numerical-refusal.json`; no unavailable partial mesh count
is invented. Unexpected faults retain the complete original plan and
completed measurements and propagate.

The refresh control discovers a mesh at rate 0.05, reuses it at rate 50 and
checks the result independently. The coarse reused mesh fails the same
`2e-6` accuracy rule. Fresh discovery at rate 50 must pass it. Compatible
shapes and finite outputs therefore do not authorize parameter-wide reuse.
This simple control supplies no support-wide bound for another model.

## Reproduce and inspect

Use a fresh directory; the benchmark refuses to overwrite a prior run:

```sh
uv sync --dev --python 3.12
uv run --no-sync python -m benchmarks.replay_lifecycle /tmp/replay-lifecycle-new
uv run --no-sync python -m examples.illustrate_replay_lifecycle \
  --native-directory /tmp/replay-lifecycle-new
uv run --no-sync python -m examples.illustrate_replay_lifecycle --check
```

The committed [plan](../assets/replay-lifecycle/plan.json),
[discovery ledger](../assets/replay-lifecycle/discovery.json),
[stage measurements](../assets/replay-lifecycle/policies.json),
[refresh control](../assets/replay-lifecycle/refresh.json) and
[vector PDF](../assets/replay-lifecycle/figure.pdf) accompany the figure.
Verification independently checks retained meshes, original index coverage,
raw states, analytic/SciPy references and refusal/refresh outcomes without
rerunning timing measurements. GPU, CuPy, applied-model adoption and a
general ragged-batch API remain separate work.
