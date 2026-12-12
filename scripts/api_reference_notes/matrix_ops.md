## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### SparseAdapter <a id="fields-op_engine-matrix_ops-sparseadapter"></a>

| Field | Meaning and contract |
| --- | --- |
| `ecosystem_id` | Nonempty stripped registry identifier for this sparse/operator ecosystem. |
| `issparse` | Structural predicate selecting supported left operators; also selects right operators unless accepts_right is supplied. |
| `factorize` | Optional legacy left-operator factorization callback; supplied together with solve/cache_key and mutually exclusive with linear_solver. |
| `solve` | Optional legacy callback applying a prepared factorization/right operator to native RHS values. |
| `cache_key` | Optional legacy callback giving left/right identity-cache keys; cached entries retain operators and guard shape/dtype. |
| `linear_solver` | Optional checked uncached eager NumPy solver callback, mutually exclusive with the legacy callback trio. |
| `solve_options` | True-residual thresholds/budget for linear_solver; custom values require that route. |
| `preconditioner` | Optional inverse action for linear_solver; legacy factorization route refuses it. |
| `context` | Optional caller-owned linear_solver context/preparation identity; engine infers no invalidation. |
| `accepts_right` | Optional mixed-right-operator predicate; None requires issparse to accept both operators. |
