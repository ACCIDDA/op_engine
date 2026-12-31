## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### NewtonLinearization <a id="fields-op_engine-newton_krylov-newtonlinearization"></a>

| Field | Meaning and contract |
| --- | --- |
| `iteration` | Zero-based current outer Newton iteration used for this linearization. |
| `iterate` | Native current nonlinear iterate supplied to the preconditioner factory; treat as immutable. |
| `problem_context` | Caller-provided nonlinear problem context, without inferred cache identity or scientific validation. |

### NewtonKrylovConfig <a id="fields-op_engine-newton_krylov-newtonkrylovconfig"></a>

| Field | Meaning and contract |
| --- | --- |
| `rtol` | Nonnegative relative outer tolerance, scaled by the initial RMS residual or, with scaled convergence, by each iterate component. |
| `atol` | Nonnegative absolute outer RMS residual tolerance in residual units, or the positive per-component scale floor with scaled convergence. |
| `max_iterations` | Maximum number of applied outer Newton updates; not an exact unroll count. |
| `damping` | Initial Newton trial step multiplier before Armijo backtracking. |
| `convergence` | Inherited outer test: residual (default) or scaled, rms(r_i / (atol + rtol * abs(x_i))) <= 1 for residuals in iterate units. |
| `early_exit` | Always true; this eager solver stops at its outer gate and rejects false. |
| `linear_options` | Independent inner checked true-L2-residual tolerances and concrete iteration budget. |
| `max_backtracks` | Maximum step-length reductions after the initial damped trial. |
| `backtrack_factor` | Multiplicative step reduction strictly between zero and one. |
| `armijo` | Required fractional RMS decrease per unit step, strictly between zero and one. |
