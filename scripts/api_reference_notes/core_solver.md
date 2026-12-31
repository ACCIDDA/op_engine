## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### CoreSolver <a id="fields-op_engine-core_solver-coresolver"></a>

| Field | Meaning and contract |
| --- | --- |
| `core` | The mutable ModelCore whose current state and history this solver advances; functional step methods retain their documented separate mutation boundary. |
| `dtype` | Native state floating dtype used for the solver's numerical arrays. |
| `state_ndim` | Number of state axes, excluding the stored output-time axis. |
| `state_shape` | Native current-state shape, excluding output time; changing layout requires a compatible solver/core. |

### AdaptiveScheduleProvenance <a id="fields-op_engine-core_solver-adaptivescheduleprovenance"></a>

| Field | Meaning and contract |
| --- | --- |
| `method` | Producing numerical method identifier used in replay compatibility checks. |
| `state_shape` | Native state dimensions, excluding the output-time axis. |
| `axis_names` | Ordered scientific state-axis names used for structural layout checks. |
| `operator_axis` | Resolved operator axis index, or None when not applicable. |
| `gamma` | Method-specific TR-BDF2 splitting parameter, or None when not applicable. |
| `nonlinear_signature` | Static nonlinear solver/kernel configuration signature, not retained iteration arrays. |
| `discovery_settings` | Ordered descriptive name/value strings for discovery controls; not a support-wide accuracy certificate. |
| `array_namespace` | Descriptive producing backend namespace name; runtime arrays are not stored here. |
| `dtype` | Descriptive producing dtype string. |
| `model_id` | Optional caller structural model identity; callback semantics are not inferred from it. |
| `reference_regime` | Optional descriptive producing parameter-regime label; not an automatic bound for other regimes. |
| `forcing_breakpoints` | Declared forcing boundaries in simulation time units, used for compatible replay. |
| `impulse_signature` | Ordered impulse time/name pairs; replay must retain compatible intervention structure. |

### NonlinearWorkDiagnostics <a id="fields-op_engine-core_solver-nonlinearworkdiagnostics"></a>

| Field | Meaning and contract |
| --- | --- |
| `solves_per_stage` | Native int32 counts mapping flattened nonlinear stages to their inner linear solves. |
| `columns_per_solve` | Native int32 counts mapping each inner solve to its flattened per-column evidence. |
| `converged` | Native Boolean convergence flags per inner-solve column, checked before diagnostic dtype conversion. |
| `iterations` | Native int32 callback iteration count per inner solve; its unit follows the concrete solver. |
| `residual_norm` | Flattened true L2 residuals per inner-solve column in integration diagnostic dtype. |
| `tolerance` | Flattened per-column checked residual thresholds in integration diagnostic dtype; same residual units. |
| `termination` | Native int32 termination codes per nonlinear stage; zero means unspecified for the dense default. |
| `jvp_evaluations` | Native int32 Jacobian-vector product counts per nonlinear stage. |
| `backtracks` | Native int32 backtracking counts per nonlinear stage. |

### NonlinearIntegrationDiagnostics <a id="fields-op_engine-core_solver-nonlinearintegrationdiagnostics"></a>

| Field | Meaning and contract |
| --- | --- |
| `converged` | Native scalar Boolean aggregate for accepted/replayed nonlinear steps; validate explicitly with require_converged outside compiled execution. |
| `step_converged` | Native Boolean convergence flag per attempted step, including rejected adaptive attempts. |
| `step_accepted` | Native Boolean acceptance flag per attempted step; rejected attempts remain visible. |
| `step_sizes` | Native attempted step sizes in simulation time units, in attempted-step order. |
| `stages_per_step` | Native integer counts mapping attempted steps to flattened stage evidence. |
| `stage_converged` | Native Boolean flags per flattened nonlinear stage. |
| `iterations` | Native nonlinear iteration counts per flattened stage. |
| `residual_evaluations` | Native residual callback counts per flattened stage. |
| `jacobian_evaluations` | Native Jacobian callback counts per flattened stage. |
| `initial_residual_norm` | Native starting residual norm per flattened stage, using the nonlinear solver's norm convention. |
| `residual_norm` | Native final residual norm per flattened stage; failures are not dropped. |
| `step_norm` | Native final nonlinear update norm per flattened stage. |
| `work` | Optional ragged NonlinearWorkDiagnostics for inner solves; None means no attached detailed work record. |
| `scaled_residual_norm` | Optional native scaled residual RMS per flattened stage under scaled Newton convergence; nan marks a stage without one, and None means no stage has one. |

### NonlinearIntegrationConvergenceError <a id="fields-op_engine-core_solver-nonlinearintegrationconvergenceerror"></a>

| Field | Meaning and contract |
| --- | --- |
| `diagnostics` | Complete nonlinear integration diagnostic record, retaining rejected attempts and failed accepted stages. |

### NonFiniteStepError <a id="fields-op_engine-core_solver-nonfinitesteperror"></a>

| Field | Meaning and contract |
| --- | --- |
| `components` | Flattened state indices that were non-finite in the failing attempt, or in the state or derivative it started from. |
| `step_size` | Size of the last attempted step, in simulation time units. |
| `time` | Time at which the failing step starts. |
