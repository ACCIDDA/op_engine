## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### ObservationMeasure

<a id="fields-op_engine-observations-observationmeasure"></a>

| Field | Meaning and contract |
| --- | --- |
| `kind` | Caller-declared measure kind, such as a spatial cell measure. |
| `weights` | Static weights in evaluator order; this record does not apply them to values or infer their geometry. |
| `units` | Declared measure units, or None when unspecified. Units are not dimensionally verified or converted. |

### ObservationMetadata

<a id="fields-op_engine-observations-observationmetadata"></a>

| Field | Meaning and contract |
| --- | --- |
| `output_shape` | Shape after evaluator reductions, excluding time. |
| `coordinates` | Ordered output axis names and coordinate labels. |
| `units` | Declared output units; no dimensional verification is implied. |
| `state_dependencies` | Direct state base dependencies. |
| `parameter_shapes` | Direct parameters and complete input shapes. |
| `measure_requirements` | Named measures already applied by the evaluator. |
| `time_dependent` | Whether the expression explicitly references time. |
| `description` | Optional scientific interpretation. |

### ObservationSpec

<a id="fields-op_engine-observations-observationspec"></a>

| Field | Meaning and contract |
| --- | --- |
| `name` | Unique key within one observation selection. |
| `eval_fn` | Callback receiving time, one native state and keyword parameters. Its result must preserve the state namespace/dtype and metadata shape. |
| `metadata` | Static output description; no automatic unit conversion, coordinate interpolation or extra physical weighting is performed. |

### ObservationSeries

<a id="fields-op_engine-observations-observationseries"></a>

| Field | Meaning and contract |
| --- | --- |
| `spec` | Evaluator and static metadata used to construct this series. |
| `values` | Stacked native output values with a leading stored-time axis. Scalar outputs have shape (n_output_times,). Units are declared by spec.metadata.units. Treat arrays as immutable; the record does not make native buffers read-only or detach autodiff history. |

### ObservationDiagnostics

<a id="fields-op_engine-observations-observationdiagnostics"></a>

| Field | Meaning and contract |
| --- | --- |
| `evaluation_count` | Number of instantaneous callback invocations, not solver steps or scalar output elements. |
| `temporal_interpolation` | Always "none"; only supplied states are evaluated. |
| `dense_output_order` | Always None; no continuous extension is provided. |
| `error_estimate` | Always None; absence is not a zero error estimate or an accuracy certificate for the supplied trajectory or callback. |

### ObservationResult

<a id="fields-op_engine-observations-observationresult"></a>

| Field | Meaning and contract |
| --- | --- |
| `times` | Detached host tuple of stored output times in the producer's time units; this is not an accepted/rejected internal-step history. |
| `series` | Read-only name-to-series mapping. Its native value buffers retain their backend/autodiff semantics and must be treated as immutable; mapping immutability does not freeze the buffers. |
| `diagnostics` | Evaluation coverage and explicit absence of interpolation and numerical error estimates. No statistical uncertainty is added. |
