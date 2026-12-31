## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### AdaptiveSchedule <a id="fields-flepimop2-engine-op_engine-adaptiveschedule"></a>

| Field | Meaning and contract |
| --- | --- |
| `method` | Provider numerical method identifier used to validate replay configuration. |
| `step_schedule` | Core immutable accepted-step schedule with output grid and optional provenance. |
| `rtol` | Discovery relative error tolerance, retained for configuration compatibility. |
| `atol` | Discovery absolute error tolerance in state units. |
| `dt_init` | Optional first step of the whole discovery run in time units; None estimates it. |
| `max_reject` | Discovery rejected-attempt budget per adaptive advance. |
| `max_steps` | Discovery total internal-step budget. |
| `dt_min` | Discovery minimum step-size control in time units. |
| `dt_max` | Discovery maximum step-size control in time units. |
| `safety` | Discovery controller safety multiplier. |
| `fac_min` | Discovery minimum proposed step-size multiplier. |
| `fac_max` | Discovery maximum proposed step-size multiplier. |
| `gamma` | Optional method-specific TR-BDF2 split coefficient. |
| `strict` | Retained strict numerical-contract policy. |
| `state_layout` | Producing flat, pytree or compiler-proven block state representation. |
| `block_axis` | Optional declared independent block axis. |
| `context_signature` | Optional structural system/layout/parameter-shape/tag signature; not a hash of dynamic parameter values. |
| `forcing_breakpoints` | Declared forcing-change times that the frozen schedule must respect. |

### IndependentBlockSchedule <a id="fields-flepimop2-engine-op_engine-independentblockschedule"></a>

| Field | Meaning and contract |
| --- | --- |
| `blocks` | Nonempty tuple of separately discovered compatible AdaptiveSchedule objects, in compiler-axis order. |
| `block_axis` | Compiler-proven independent state axis name. |
| `context_signature` | Structural whole-system/layout signature; per-block contexts additionally bind axis and block position. |

### AdaptiveReplayDiagnostics <a id="fields-flepimop2-engine-op_engine-adaptivereplaydiagnostics"></a>

| Field | Meaning and contract |
| --- | --- |
| `accurate` | Native Boolean aggregate(s) indicating whether checked frozen steps meet the declared local-error policy; not a global solution-error bound. |
| `max_error_norm` | Native maximum scaled embedded local-error norm over replayed steps. |
| `inaccurate_steps` | Native count of replayed steps exceeding the local-error threshold. |
| `step_count` | Native count of checked replayed steps. |
| `error_factor` | Declared multiplier on the unit local-error threshold, at least one. |

### AdaptiveRunResult <a id="fields-flepimop2-engine-op_engine-adaptiverunresult"></a>

| Field | Meaning and contract |
| --- | --- |
| `trajectory` | Public native two-dimensional output array: first column is time, remaining columns are flattened state coordinates, with one row per requested output. Structured internal layouts are formatted before return. |
| `schedule` | Frozen shared or independent-block schedule used/produced by this run. |
| `diagnostics` | Optional nonlinear convergence/work diagnostics; None for paths without attached nonlinear solves. |
| `replay_diagnostics` | Optional aggregate frozen local-error diagnostics; absence is not an accuracy certificate. |
| `block_replay_diagnostics` | Optional AdaptiveReplayDiagnostics with per-block vector fields in original compiler-axis order; not a tuple of diagnostic objects. |

### PreparedExecution <a id="fields-flepimop2-engine-op_engine-preparedexecution"></a>

| Field | Meaning and contract |
| --- | --- |
| `signature` | Static execution-plan/cache signature; dynamic array contents remain outside the key. |
| `method` | Prepared numerical method identifier. |
| `output_times` | Immutable tuple of requested output times, in simulation time units. |
| `internal_step_count` | Number of internal steps retained by the prepared plan, distinct from output count. |
| `adaptive` | Whether the prepared plan uses a frozen adaptive schedule; invocation does not differentiate live controller decisions. |

### OpEngineFlepimop2Engine <a id="fields-flepimop2-engine-op_engine-opengineflepimop2engine"></a>

| Field | Meaning and contract |
| --- | --- |
| `module` | Provider module identity used by the FlepiMoP engine registry. |
| `state_change` | Framework state-change semantics declared by this engine. |
| `config` | Validated provider configuration; changes affecting prepared/replay context require compatible preparation or rediscovery. |

### OpEngineEngineConfig <a id="fields-flepimop2-engine-op_engine-config-opengineengineconfig"></a>

| Field | Meaning and contract |
| --- | --- |
| `mode` | Deterministic, stochastic or hybrid execution mode; selects the applicable numerical controls. |
| `method` | Deterministic numerical method identifier. |
| `stochastic_method` | Discrete reaction solver identifier for stochastic/hybrid execution. |
| `stochastic_reactions` | Explicit selected reaction names for the jump component; scientific partitioning remains the caller's responsibility. |
| `hybrid_split_order` | Drift-first or jump-first operator composition for hybrid execution. |
| `random_seed` | Optional nonnegative root random seed; stream ownership and replicate addresses retain their separate contracts. |
| `replicate_axis` | Optional compiler-declared independent stochastic replicate axis name. |
| `replicate_breakpoints` | Optional forcing-boundary tuple per replicate, in replicate order and simulation time units. |
| `tau_max_step` | Optional positive tau-leaping maximum step in simulation time units. |
| `tau_negative_policy` | Explicit negative-count refusal or fractional-clip policy; clipping is not an exact SSA claim. |
| `stochastic_max_steps` | Positive stochastic leap/step budget. |
| `tau_leap_tolerance` | Finite adaptive tau-leap tolerance strictly between zero and one; controls the declared heuristic. |
| `tau_critical_threshold` | Nonnegative count threshold for identifying critical reaction channels. |
| `tau_exact_fallback_multiplier` | Nonnegative multiplier controlling declared exact fallback in adaptive tau execution. |
| `tau_max_retries` | Nonnegative adaptive leap retry budget. |
| `ssa_max_events` | Positive exact SSA event budget. |
| `thinning_rate_bound` | Optional finite nonnegative total-rate envelope used by bounded thinning; the caller establishes validity. |
| `thinning_max_candidates` | Positive bound on all thinning candidates, including rejected/expired candidates. |
| `forcing_breakpoints` | Strictly ordered known forcing-change times shared by the execution. |
| `state_layout` | Flat, pytree or compiler-proven block native state representation. |
| `block_axis` | Optional compiler-proven independent deterministic block axis. |
| `block_schedule` | Shared mesh or independently discovered per-block meshes. |
| `block_batching` | Group independent frozen plans by equal total length or execute serially; an execution policy, not a speed guarantee. |
| `block_batch_size` | Optional positive cap on independent-block batch size. |
| `adaptive` | Whether to discover/use adaptive deterministic step schedules. |
| `adaptive_replay` | Automatic, unrolled or compact frozen-schedule execution strategy. |
| `replay_checkpoint` | Rematerialization policy for compact JAX adaptive replay; none, step or chunk. |
| `fixed_checkpoint` | Legacy fixed DOPRI5 rematerialization enum, distinct from fixed_scan_checkpoint. |
| `fixed_loop` | Optional auto/scan/unroll fixed explicit loop choice; None preserves legacy dispatch. |
| `fixed_scan_checkpoint` | Strict Boolean requesting JAX scan-body rematerialization; requires fixed_loop='scan'. |
| `checkpoint_chunk_size` | Positive number of internal steps per rematerialization chunk. |
| `schedule_tag` | Optional caller structural context tag; update for relevant external model/context changes. |
| `replay_error_factor` | Finite multiplier at least one for checked scaled local replay errors; not a global accuracy bound. |
| `fixed_max_step` | Optional finite positive fixed internal-step upper bound, in simulation time units. |
| `strict` | Whether numerical method/kernel contracts must be enforced rather than permissively adapted. |
| `rtol` | Nonnegative relative adaptive error tolerance. |
| `atol` | Nonnegative absolute adaptive error tolerance in state units. |
| `dt_init` | Optional finite positive first step of the whole discovery run in simulation time units; None estimates it. |
| `max_reject` | Positive rejection guard for adaptive advancement. |
| `max_steps` | Positive adaptive internal-step budget. |
| `dt_min` | Nonnegative minimum controller step in simulation time units. |
| `dt_max` | Positive maximum controller step in simulation time units; infinity means no finite cap. |
| `safety` | Positive adaptive-controller safety factor. |
| `fac_min` | Positive minimum step-size update multiplier. |
| `fac_max` | Positive maximum step-size update multiplier. |
| `gamma` | Optional TR-BDF2 split coefficient strictly between zero and one. |
| `operator_axis` | State-axis name or index along which applicable implicit operators act. |
| `operators` | Caller/provider operator specifications keyed by configured stages; validity depends on the selected method/layout. |

### AdaptiveScheduleAccuracyError <a id="fields-flepimop2-engine-op_engine-adaptivescheduleaccuracyerror"></a>

| Field | Meaning and contract |
| --- | --- |
| `diagnostics` | Failed frozen-mesh local-error diagnostic record; rediscovery or an independently justified policy is required before relying on this replay. |
