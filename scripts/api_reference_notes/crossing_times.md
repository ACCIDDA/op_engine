## Record field contracts

### CrossingTimes

<a id="fields-op_engine-crossing_times-crossingtimes"></a>

| Field | Meaning and contract |
| --- | --- |
| `time` | Crossing time in the unit of the stored times and the dtype of the values, or NaN where crossed is false. |
| `crossed` | Boolean array; false if the level is not crossed within the stored times, or not before the first value or slope that is not finite. |
| `slope` | Derivative of the series at the crossing, per unit of time, or NaN where crossed is false. A small magnitude means a sensitive time. |
