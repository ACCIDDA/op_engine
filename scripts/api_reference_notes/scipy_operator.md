## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### BandedOperator <a id="fields-op_engine-scipy_operator-bandedoperator"></a>

| Field | Meaning and contract |
| --- | --- |
| `bands` | Caller-owned real NumPy compact band array with shape (lower+upper+1,n); treat buffers as immutable during solves. |
| `lower` | Nonnegative number of subdiagonals in SciPy band storage. |
| `upper` | Nonnegative number of superdiagonals in SciPy band storage. |

### ScipyGmresSolver <a id="fields-op_engine-scipy_operator-scipygmressolver"></a>

| Field | Meaning and contract |
| --- | --- |
| `restart` | Optional positive Krylov restart length; max_iterations in the request counts SciPy GMRES restart cycles for this adapter. |
