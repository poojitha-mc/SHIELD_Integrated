# SHIELD — Person 1 implementation plan

## Objective

Person 1 (Saanvi Devi) builds **Behavioural Intelligence & Federated Learning**. The module will ingest synthetic multi-cloud Non-Human Identity (NHI) telemetry, learn sequential behaviour with an LSTM, train locally at AWS/Azure/GCP, and aggregate model parameters using Federated Averaging (FedAvg). Its integration output is `AnomalyResult` for Person 2.

## Scope and boundary

Included: telemetry generation, feature engineering, rolling windows, supervised LSTM anomaly scoring, local cloud training, weighted FedAvg, evaluation, reproducibility, tests, and the output interface.

Excluded: graphs/GraphSAGE, KL divergence, risk fusion, zero-trust decisions, policy/access control, reinforcement learning, digital twins, remediation, explainability UI, APIs, dashboards, and blockchain.

The supplied conversation text is the available roadmap reference. A separate accessible copy of `Roadmap.pdf` was not present in this workspace at setup time.

## Architecture and data flow

```text
Raw AWS / Azure / GCP NHI telemetry
  -> feature engineering
  -> NHI-grouped chronological rolling windows
  -> LSTM anomaly score in [0, 1]
  -> local cloud model training
  -> weighted FedAvg of model parameters
  -> global model
  -> AnomalyResult(anomaly_score, behavior_vector)
  -> Person 2
```

The central server will receive only model parameters, sample counts, and permitted metrics. Raw AWS, Azure, and GCP telemetry remains with its own simulated client. This reduces raw-log sharing, but basic FedAvg is not a complete defence against inference attacks.

## Implementation phases and current status

1. **Complete:** setup and deterministic synthetic telemetry.
2. **Complete:** leakage-safe feature engineering and rolling tensors `(batch_size, sequence_length, feature_dim)`.
3. **Complete:** supervised PyTorch LSTM, validation threshold selection, and evaluation plots.
4. **Complete:** local cloud clients, weighted FedAvg, global server, and federated rounds.
5. **Implemented:** `AnomalyResult`, Person 2 interface, and automated tests. Cross-person integration and broader reproducibility/generalization review remain.

## Technology choices

- Python 3.12: project runtime, isolated in `.venv/codex312`.
- NumPy and Pandas: deterministic numerical simulation and CSV telemetry.
- PyTorch: later CPU-compatible LSTM and explicit model weights.
- scikit-learn: later scaling, metrics, and threshold selection.
- PyYAML: readable experiment configuration.
- Pytest: automated verification.

## Expected outputs

Available: raw per-cloud CSV files, a combined CSV, a generation summary, processed windows, standalone and federated checkpoints, evaluation artefacts, and `AnomalyResult` records containing `nhi_id`, `cloud_id`, `anomaly_score`, and `behavior_vector`.

## Telemetry layout and meaning

`data/raw/` holds the generated, untransformed source telemetry (one combined CSV and one private CSV per cloud). `data/processed/` is reserved for later feature-engineered data; `data/generated/` holds generation metadata rather than records.

Required numerical fields are `request_count` (automated requests in an event interval), `failed_requests` (failed requests), `data_volume` (simulated transferred units), `hour` (UTC hour), `privilege_level` (simulated numeric privilege tier), and `geographic_variance` (a 0–1 indicator of deviation from the NHI's usual location). Supporting fields make each row identifiable and interpretable: `nhi_id`, `nhi_type`, `cloud`, and `timestamp` establish the behavioural sequence; `source_location`, `resource_id`, `action`, `authentication_method`, `session_duration`, and `connection_count` support realistic context. `anomaly_pattern` and `label` are synthetic ground truth for later supervised evaluation.

## Feature engineering and rolling windows

The current feature vector has eight numerical values in this fixed order: `request_count`, `failed_requests`, `data_volume`, `hour`, `privilege_level`, `geographic_variance`, `failed_request_ratio`, and `data_per_request`. The first six are the roadmap-mandated telemetry. `failed_request_ratio = failed_requests / max(request_count, 1)` highlights failure intensity even when request volume differs. `data_per_request = data_volume / max(request_count, 1)` highlights unusual transfer size. We intentionally do not encode categorical context fields yet: this milestone's LSTM input is a clear, compact numerical behavioural vector, and no categorical field is required to meet the contract.

Each NHI is stably sorted by timestamp and split independently into its first 70% of events (train), next 15% (validation), and last 15% (test). Missing numerical values would be replaced with a **training-only median**. The mean and standard deviation used for scaling are also fitted only on training data, then reused unchanged for validation/test. This prevents data leakage: for example, calculating a mean using a future abnormal test event would leak knowledge of the test period into training.

Within each split, a length-10 rolling window advances by one event at a time: events 1–10, then 2–11, and so on. Windows never mix NHIs or cross a train/validation/test boundary. The resulting NumPy tensor has `(batch_size, sequence_length, feature_dim)` shape, where the batch is the number of windows, sequence length is 10, and feature dimension is 8.

## Testing strategy

Validate deterministic data generation, required fields, three exact cloud names, NHI types, no missing required values, valid labels, and realistic anomaly patterns. Later tests cover preprocessing leakage boundaries, rolling-window shape, LSTM score range, FedAvg mathematics, and the rule that aggregation never accepts raw telemetry.

## Person 2 integration contract

Person 2 consumes one record per scored sequence. `anomaly_score` is a float in `[0, 1]`; `behavior_vector` is an ordered numeric vector documented in `docs/part1_interface.md`. Person 2 does not need direct access to raw telemetry or LSTM internals.
