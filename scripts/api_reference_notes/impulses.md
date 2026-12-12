## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### StateImpulse <a id="fields-op_engine-impulses-stateimpulse"></a>

| Field | Meaning and contract |
| --- | --- |
| `time` | Finite intervention time in the same unit as the integration grid. |
| `update` | Caller-owned instantaneous native state-update callback; its shape, namespace and scientific meaning must satisfy the impulse contract. |
| `name` | Optional stable descriptive intervention name used in provenance; not a substitute for callback/model identity. |
