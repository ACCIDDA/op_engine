## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### NonlinearStageContext <a id="fields-op_engine-nonlinear_solver-nonlinearstagecontext"></a>

| Field | Meaning and contract |
| --- | --- |
| `time` | Physical stage time in integration time units. |
| `step_size` | Current attempted integration step size in time units. |
| `diagonal_step` | Method diagonal coefficient multiplied by step size, used in the stage residual/Jacobian. |
| `stage_index` | Zero-based method stage index for this nonlinear problem. |

### NonlinearSolveResult <a id="fields-op_engine-nonlinear_solver-nonlinearsolveresult"></a>

| Field | Meaning and contract |
| --- | --- |
| `value` | Native candidate nonlinear solution in the problem's state shape/namespace/dtype. |
| `residual` | Native final residual at the returned candidate, retaining unsuccessful outcomes. |
| `diagnostics` | Nonlinear convergence and work evidence; obtaining a result alone does not assert convergence. |

### NonlinearConvergenceError <a id="fields-op_engine-nonlinear_solver-nonlinearconvergenceerror"></a>

| Field | Meaning and contract |
| --- | --- |
| `result` | Complete failed NonlinearSolveResult; candidate, residual and diagnostics remain available without asserting convergence. |
