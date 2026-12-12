## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### ObservationSummary <a id="fields-op_engine-observation_reductions-observationsummary"></a>

| Field | Meaning and contract |
| --- | --- |
| `window` | First and last supplied static times, in the producer's time unit; a single sample gives equal endpoints. |
| `sample_count` | Number of supplied samples, including both endpoints; positive even with no selected observations. |
| `values` | Read-only name mapping to ObservationSummaryValue records; native output buffers retain their computation graphs and must be treated as immutable. |
| `diagnostics` | Callback count and explicit absence of temporal interpolation, dense output order and independent error estimate. |
| `quadrature` | The literal trapezoid identifies composite trapezoidal integration of sampled outputs, without solver dense output. |

### ObservationSummaryValue <a id="fields-op_engine-observation_reductions-observationsummaryvalue"></a>

| Field | Meaning and contract |
| --- | --- |
| `spec` | Original instantaneous observation specification, including output shape, coordinates and output units; no time axis is added. |
| `initial` | Native snapshot of the first supplied output, in instantaneous output shape and units; record immutability does not freeze its buffer. |
| `final` | Native snapshot of the last supplied output, in instantaneous output shape and units. |
| `change` | Native final-minus-initial output, in instantaneous output units; appropriate for a declared cumulative counter, not an inferred event history. |
| `integral` | Native composite-trapezoid integral of sampled outputs, in output units multiplied by producer time units; no dense output or independent error estimate is supplied. |
