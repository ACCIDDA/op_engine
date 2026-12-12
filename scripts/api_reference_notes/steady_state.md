## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### SteadyStateConvergenceError <a id="fields-op_engine-steady_state-steadystateconvergenceerror"></a>

| Field | Meaning and contract |
| --- | --- |
| `result` | Complete failed SteadyStateResult with its retained status and residual evidence. |
