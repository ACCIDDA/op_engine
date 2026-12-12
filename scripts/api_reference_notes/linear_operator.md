## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### LinearSolveOptions <a id="fields-op_engine-linear_operator-linearsolveoptions"></a>

| Field | Meaning and contract |
| --- | --- |
| `rtol` | Finite nonnegative relative true-residual tolerance; threshold is max(atol,rtol*L2(rhs)) per column. |
| `atol` | Finite nonnegative absolute true-residual threshold in RHS residual units. |
| `max_iterations` | Positive callback iteration budget; concrete adapters declare whether iterations mean inner steps or restart cycles. |

### LinearSolveRequest <a id="fields-op_engine-linear_operator-linearsolverequest"></a>

| Field | Meaning and contract |
| --- | --- |
| `operator` | Caller-owned square linear operator for the original system, with matching native shape and dtype. |
| `rhs` | Real floating NumPy vector or matrix of independent RHS columns; output must preserve its shape. |
| `options` | True-residual thresholds and callback iteration budget. |
| `preconditioner` | Optional approximate-inverse ActionOperator with matching shape/namespace/dtype; the concrete solver declares its side/use or rejects it. |
| `context` | Optional caller-owned preparation/cache identity payload; engine does not infer invalidation or own a callback cache. |

### LinearSolveCandidate <a id="fields-op_engine-linear_operator-linearsolvecandidate"></a>

| Field | Meaning and contract |
| --- | --- |
| `value` | Solver candidate with the original RHS shape; this has not yet passed the engine's true-residual check. |
| `success` | The callback's own termination status; a false status is not overridden by a small true residual. |
| `iterations` | Callback-reported iteration count in its documented units. |
| `message` | Optional callback termination explanation, retained independently of residual validation. |

### LinearSolveDiagnostics <a id="fields-op_engine-linear_operator-linearsolvediagnostics"></a>

| Field | Meaning and contract |
| --- | --- |
| `converged` | NumPy Boolean flags, shape (1,) for vector RHS or (n_columns,) for matrix RHS; require callback success, finite candidate/norms and original true-residual acceptance. |
| `residual_norm` | NumPy true L2 residual per RHS column for the original operator, not a preconditioned residual. |
| `tolerance` | NumPy acceptance threshold per RHS column in the same residual units. |
| `iterations` | Callback-reported iteration count in concrete solver units. |
| `message` | Optional retained callback termination explanation. |

### LinearSolveResult <a id="fields-op_engine-linear_operator-linearsolveresult"></a>

| Field | Meaning and contract |
| --- | --- |
| `value` | Checked candidate solution preserving RHS shape; inspect diagnostics or require convergence before use. |
| `diagnostics` | Per-column original-residual acceptance and callback work/status evidence. |

### LinearSolveError <a id="fields-op_engine-linear_operator-linearsolveerror"></a>

| Field | Meaning and contract |
| --- | --- |
| `result` | Complete failed LinearSolveResult, including candidate and per-column true-residual evidence; failure remains unsuccessful. |
