# Person 1 → Person 2 interface

## Input to Person 1

Raw NHI telemetry with cloud, identity, timestamp, and the required telemetry measures. Person 1 maintains the raw records locally for each simulated cloud.

## Output: `AnomalyResult`

One output record represents an NHI behavioural sequence:

```json
{
  "nhi_id": "nhi_0001",
  "cloud_id": "AWS",
  "anomaly_score": 0.0,
  "behavior_vector": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}
```

| Field | Type | Contract |
|---|---|---|
| `nhi_id` | string | Stable NHI identifier. |
| `cloud_id` | string | Exactly `AWS`, `Azure`, or `GCP`. |
| `anomaly_score` | float | LSTM score in `[0.0, 1.0]`. |
| `behavior_vector` | array of 8 finite floats | Mean of the scaled feature values across the scored 10-event window. Order: `request_count`, `failed_requests`, `data_volume`, `hour`, `privilege_level`, `geographic_variance`, `failed_request_ratio`, `data_per_request`. |

Scaling uses imputation values, means, and standard deviations stored in the model checkpoint and fitted on training data only. `AnomalyResult.to_dict()` produces the JSON-friendly representation shown above. The result does not expose raw telemetry or depend on model internals.
