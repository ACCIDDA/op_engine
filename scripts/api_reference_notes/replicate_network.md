## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### ReplicateReactionNetwork <a id="fields-op_engine-replicate_network-replicatereactionnetwork"></a>

| Field | Meaning and contract |
| --- | --- |
| `stoichiometry` | Shared eager NumPy matrix (local species,local channels), with the compiler replicate axis removed; this bank adapter is NumPy-only. |
| `channel_names` | Ordered expanded channel labels shared across the replicate bank. |
| `channel_reactions` | Ordered parent-reaction names for those channels. |
| `n_replicates` | Number of independent replicate lanes declared by the compiler layout. |
| `forcing_breakpoints` | Shared declared forcing-change times in simulation time units, not a per-replicate nested schedule. |
