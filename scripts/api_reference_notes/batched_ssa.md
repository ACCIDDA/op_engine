## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### BatchedSSAConfig <a id="fields-op_engine-batched_ssa-batchedssaconfig"></a>

| Field | Meaning and contract |
| --- | --- |
| `max_events` | Positive event budget per replicate per output interval; exhaustion raises rather than silently truncating. |
| `forcing_breakpoints` | Shared known forcing-change times, in simulation time units; empty means no declared boundaries. |
| `replicate_breakpoints` | Optional per-replicate forcing boundaries in bank order; these supplement shared boundaries rather than infer arbitrary time dependence. |

### BatchedDirectSSASolver <a id="fields-op_engine-batched_ssa-batcheddirectssasolver"></a>

| Field | Meaning and contract |
| --- | --- |
| `core` | Mutable NumPy ModelCore storing (local species,replicate) state and optional output history. |
| `stoichiometry` | Copied finite integer-valued NumPy matrix (local species,channel), shared by replicate lanes. |
| `sweeps` | Count of vectorized event-loop sweeps retained from execution; not the sum of replicate event counts. |
| `events` | Retained total accepted reaction-event count across the replicate bank. |
