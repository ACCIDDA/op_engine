## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### SensitivitySystem <a id="fields-op_engine-sensitivities-sensitivitysystem"></a>

| Field | Meaning and contract |
| --- | --- |
| `rhs` | Smooth deterministic RHS callback bound to the same physical coordinates/model as the derivative artifact. |
| `derivatives` | Structural derivative producer declaring ordered state, RHS/measurement parameter and observable coordinates. |
| `initial_parameters` | Distinct initial-only parameter names appended to derivative parameters; excluded from RHS/derivative callbacks and represented by explicit initial derivatives. |

### SensitivityInitial <a id="fields-op_engine-sensitivities-sensitivityinitial"></a>

| Field | Meaning and contract |
| --- | --- |
| `state` | Native initial state vector of shape (N,) in declared state order. |
| `parameter_derivatives` | Required native initial derivative matrix (N,P), including explicit zeros for parameter-independent initial conditions. |

### SensitivityOptions <a id="fields-op_engine-sensitivities-sensitivityoptions"></a>

| Field | Meaning and contract |
| --- | --- |
| `solver` | RunConfig for the supported smooth fixed explicit method; adaptive, impulse and unsupported operator paths are refused. |
| `store_history` | Whether to retain each requested output; False retains only the final output. |
| `max_augmented_states` | Positive bound on state plus sensitivity augmented dimension; not a process-memory bound. |
| `max_output_bytes` | Positive bound on retained numerical output bytes; excludes temporary arrays, AD graphs and compiler memory. |

### SensitivitySolution <a id="fields-op_engine-sensitivities-sensitivitysolution"></a>

| Field | Meaning and contract |
| --- | --- |
| `source_model` | Derivative producer's source model digest; not an independent scientific-adequacy certificate. |
| `state_names` | Ordered N physical state coordinates. |
| `parameter_names` | Ordered P total parameter names: derivative-artifact RHS/measurement parameters followed by initial-only names. |
| `observable_names` | Ordered M scalar observation coordinates. |
| `times` | Static retained output times; final-only unless history was requested. |
| `mesh` | Requested fixed solver mesh, including outputs not retained in final-only mode. |
| `states` | Native retained states, shape (T,N), in physical coordinates. |
| `parameter_derivatives` | Native forward sensitivities, shape (T,N,P), including initial-condition effects. |
| `observable_derivatives` | Native total measurement sensitivities, shape (T,M,P); excludes observation noise/prior curvature/nuisance elimination. |
| `augmented_dimension` | Number of scalar state and sensitivity variables evolved together. |
| `options` | Validated integration/storage options used for this solve. |
