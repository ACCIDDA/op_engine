## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### ThinningSample <a id="fields-op_engine-thinning_ssa-thinningsample"></a>

| Field | Meaning and contract |
| --- | --- |
| `waiting_time` | Finite positive real floating native scalar exponential candidate wait, in simulation time units. |
| `uniform` | Independent finite real floating native scalar uniform variate in [0,1), used for candidate acceptance. |
