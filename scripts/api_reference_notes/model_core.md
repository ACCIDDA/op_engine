## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### ModelCore <a id="fields-op_engine-model_core-modelcore"></a>

| Field | Meaning and contract |
| --- | --- |
| `axis_coords` | Host floating coordinate arrays keyed by state-axis name; conversion can alias already compatible inputs. Numerical layout remains authoritative. |
| `axis_names` | Ordered state-axis names used for named-axis lookup. |
| `current_state` | Native mutable current state buffer, excluding stored output time. |
| `current_step` | Current output-grid index advanced by the core's public mutation methods. |
| `dt` | Mean of output-grid differences as a host float, or zero for a single output; use get_dt for a particular nonuniform interval. |
| `dt_grid` | Host NumPy differences between requested output times, converted to core dtype; empty for a single output. |
| `dtype` | Native floating dtype selected for state allocation. |
| `n_states` | Declared primary state-axis size. |
| `n_subgroups` | Declared subgroup-axis size for the conventional two-axis layout. |
| `n_timesteps` | Number of requested output grid points. |
| `state_array` | Optional stored native output history with leading output-time axis; None when history is disabled. |
| `state_shape` | Current native state shape, excluding output time. |
| `store_history` | Whether core advancement retains requested output states. |
| `time_grid` | Host NumPy requested output times; conversion may alias compatible caller input. These are not all accepted/rejected adaptive internal steps. |
