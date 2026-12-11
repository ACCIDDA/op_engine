# Individual intervention windows in a deterministic cohort

A cohort can have a different on/off forcing value for each individual without
splitting the solve into separate runs. Use the existing `previous` time-table
interpolation with a `(time, replicate)` parameter buffer. Construct its time
axis from the union of every individual's jump coordinates. The system provider
publishes that axis as forcing boundaries, and the engine combines it with any
explicit `forcing_breakpoints`.

This is an executed development-source qualification of existing interfaces,
not a new table or solver API. Use the version selector and the exact source
revision when reproducing it; a development example does not establish support
in every older published pair.

## Manufactured transfer control

For individual `i`, mass transfers from `x[i]` to `z[i]` at rate `k[i]` only on
`[start[i], stop[i])`. Initial mass is one in `x` and zero in `z`. Time units
are caller-declared and rates have reciprocal time units. The independent
reference is

\[
x_i(t)=\exp\{-k_i\max(0,\min(t,\mathrm{stop}_i)-\mathrm{start}_i)\},
\qquad z_i(t)=1-x_i(t).
\]

| Individual | Start | Stop | Rate | Final x at t = 2 |
| --- | ---: | ---: | ---: | ---: |
| r0 | 0.3 | 1.1 | 0.8 | 0.5272924 |
| r1 | 0.7 | 1.7 | 1.2 | 0.3011942 |
| r2 | 0.0 | 0.7 | 0.4 | 0.7557837 |

The last window closes when another opens. Output coordinates include jump
coordinates and points between them. The control compares the cohort against
this analytic integral and actual one-individual solves with their own smaller
time axes. It also checks each individual's conserved total.

From the repository checkout, using the contributor setup:

```shell
just provider-sync
flepimop2-op_engine/.venv/bin/python flepimop2-op_engine/examples/cohort_interventions.py
```

The script prints both calculated and analytic final `x` values. The source
below is the same file exercised by the provider tests and copied into their
clean installed-wheel environment.

```python
--8<-- "flepimop2-op_engine/examples/cohort_interventions.py"
```

## Boundaries, accuracy and cost

Fixed explicit steps are split at declared jumps. Within a segment, stage
queries at its outgoing endpoint use the incoming forcing value; the following
segment starts with the new value. Declaring output times alone is not a
substitute for supplying forcing boundaries. Smooth-segment step/tolerance
refinement and independent output references remain necessary for a new model.

The six controls cover NumPy RK4 flat fixed execution, NumPy DOPRI5 shaped
adaptive execution, JAX RK4 flat fixed execution, JAX DOPRI5 shaped adaptive
execution, prepared JAX RK4 and prepared JAX DOPRI5 replay. State/rate input buffers use
float32; host-declared/output coordinates use float64 and include the
non-binary-exact 0.3, 0.7 and 1.1 boundaries. Provider
packing and trajectory storage retain their existing dtype contracts. The
explicit reference tolerances are bounded manufactured checks, not general
state or sensitivity error guarantees.

The deterministic shared solve respects the **union** of all declared jumps.
It does not give each individual an independent clock or controller, and an
additional individual's boundaries can increase work for the entire cohort.
No speedup is claimed. Exact SSA's `replicate_breakpoints` declaration belongs
to its independent-clock stochastic path; do not pass it as a deterministic
engine option. The common idea is one ordered schedule per individual, encoded
here on the existing time-table union.

The example helper constructs fixed tables on the host over `[0, 2]` and returns
host arrays for comparison. It is not a differentiable intervention-design API;
changing event times, differentiating through construction, state-triggered
switches, GPU execution and arbitrary backend combinations are outside this
qualification. Caller-owned schedules and rates are not scientific treatment
recommendations. Reuse the existing numerical and derivative contracts for the
intended application.
