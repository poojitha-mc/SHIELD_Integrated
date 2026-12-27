# S.H.I.E.L.D. — Integrated Security Prototype

For a beginner-friendly walkthrough and project-review preparation, see [README_FOR_REVIEW.md](README_FOR_REVIEW.md).
For a short plain-language introduction, see [README_FOR_NEWCOMERS.md](README_FOR_NEWCOMERS.md).
For a click-by-click presentation script with suggested narration, see [README_DEMO_WALKTHROUGH.md](README_DEMO_WALKTHROUGH.md).

**S.H.I.E.L.D.** (Self-Healing Intelligent Enterprise Logic Defense) is an academic prototype for assessing non-human identity (NHI) activity and reviewing containment actions. It combines the federated LSTM and Person 2 GraphSAGE/SAC pipeline with a FastAPI service, Streamlit command dashboard, graph-backed Digital Twin, explainability, and a hash-chained SQLite audit log.

This package uses synthetic telemetry and simulated containment. It does not connect to cloud providers or apply real access-control changes.

## What the prototype runs

1. **Detection:** a trained federated LSTM evaluates ten chronological events for one NHI and cloud.
2. **Graph risk:** GraphSAGE scores the identity using the stored enterprise NHI graph and the current behavior vector.
3. **Aggregate risk:** `RiskEngine` combines anomaly (0.75), structural (0.15), and KL evidence-concentration (0.10) scores into a bounded 0–1 value. The weights emphasize the trained LSTM anomaly score while retaining GraphSAGE and KL signals; they are prototype calibration parameters and should be recalibrated against a representative validation set before production use.
4. **Decision:** Zero Trust applies a deterministic `BLOCK`/`ALLOW` guard; the trained discrete SAC policy recommends `MONITOR`, `MICRO_SEGMENT`, `ISOLATE`, or `REVOKE_CREDENTIAL`.
5. **Digital Twin:** the user simulates the action against an in-memory topology. Only proposals below the configured disruption limit can be executed, and execution mutates only that simulated topology.
6. **Explanation and audit:** a plain-language explanation is generated and the simulated execution is recorded in a SQLite SHA-256 hash chain.

```text
10 telemetry records
        |
        v
RealDataProvider -> Federated LSTM -> AnomalyResult
        |
        +--> GraphSAGE structural score
        +--> KL feature-evidence score
                    |
                    v
              RiskEngine
                    |
                    v
DecisionEngine: Zero Trust guard + discrete SAC recommendation
                    |
                    v
Digital Twin simulation -> safe simulated execution -> explanation + audit
        |                         |
        +------ FastAPI ----------+------ Streamlit dashboard
```

## Quick start

Use Python 3.11 or 3.12, open a terminal in this directory, and create an isolated environment:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The archive includes the trained LSTM, GraphSAGE, and SAC checkpoints plus synthetic telemetry and preprocessed training windows. Run the CLI pipeline:

```powershell
python -m scripts.run_shield --nhi-id nhi_0001 --start 0
```

The command prints JSON with `state`, `anomaly`, `risk`, and `decision`.

## Run the API and dashboard

Start the FastAPI backend in one terminal:

```powershell
uvicorn api.main:app --reload
```

Open a second terminal and run the dashboard:

```powershell
streamlit run dashboard/app.py
```

Open the Streamlit URL shown in the terminal (normally `http://localhost:8501`). The dashboard evaluates the bundled telemetry with trained models and lets you choose an identity, chronological window, and response action in the Digital Twin page.

### Overview demo controls

The Overview page has an identity selector, chronological window selector, and **Evaluate window** button. Each click sends that ten-record window through the LSTM, GraphSAGE, risk, and policy pipeline. The LOW/MEDIUM/HIGH chart shows the latest model assessment per identity; the recent decision feed shows completed assessments. Both update after an evaluation. The feed is an assessment history for this app session, not a cloud event stream. Threat Detection, Risk Analysis, Zero Trust, and AI Decision Engine each show the output of a different pipeline stage.

The Enterprise Graph labels only the selected identity; hover over any node for its type, cloud, state, and available risk. The graph is built from bundled telemetry-derived topology. Replace this source with authoritative IAM, API, and service dependency data before production use.

- **High-risk** counts identities whose aggregate score is at least `0.70`.
- **Active threats** counts identities whose current Zero Trust decision is `BLOCK`; this can differ from the high-risk count because the policy also checks the LSTM validation threshold.
- **Actions executed** counts safe Digital Twin remediations in this app session. It does not mean a cloud account was changed.
- The response status shows the current synchronous process state and returns to Assessed or Monitoring after a pipeline call; it does not remain at Detecting.

The included 20,000-event, 100-identity AWS/Azure/GCP dataset is synthetic and seeded for reproducibility. A suitable demo introduction is: “Today I’m demonstrating the complete S.H.I.E.L.D. pipeline against 20,000 synthetically generated multi-cloud telemetry events. The environment is controlled, and containment actions are simulated in the Digital Twin.” Do not describe the telemetry as live cloud traffic.

Useful API routes:

| Method | Route | Purpose |
| --- | --- | --- |
| `GET` | `/health` | Model artifact and service status |
| `GET` | `/entities` | Model-scored NHI summary rows |
| `GET` | `/telemetry/{nhi_id}?start=0` | Ten demo records for one identity |
| `GET` | `/risk/{nhi_id}` | Current risk result |
| `GET` | `/decision/{nhi_id}` | Zero Trust and SAC decision |
| `GET` | `/graph` | Current Digital Twin topology |
| `POST` | `/evaluate-action` | Run detection, risk, decision, and Twin simulation |
| `POST` | `/remediate` | Execute the previous simulation if it is safe |
| `POST` | `/run-attack-simulation` | Evaluate and execute only if safe |
| `GET` | `/audit` | Audit rows and hash-chain verification |
| `GET` | `/metrics` | Pipeline and demo-mode counters |

Example PowerShell API request:

```powershell
Invoke-RestMethod -Method Post `
  -Uri http://localhost:8000/evaluate-action `
  -ContentType application/json `
  -Body '{"nhi_id":"nhi_0001","action":"MONITOR"}'
```

To submit your own window, send exactly ten records in the `records` array. Each record must contain `nhi_id`, `cloud`, `request_count`, `failed_requests`, `data_volume`, `hour`, `privilege_level`, and `geographic_variance`. All ten records must identify the same NHI and cloud. `start` selects a different ten-event window from the bundled CSV when `records` is omitted.

## Model and data details

### Federated LSTM

`models/federated_global_lstm.pt` is the global federated checkpoint. `results/federated_test_metrics.json` contains the per-cloud thresholds selected on validation windows. Inference preprocesses the input with the statistics saved in the checkpoint and returns an anomaly score and an eight-value standardized behavior vector.

### GraphSAGE

`graph/builder.py` constructs one graph node per NHI. It links identities that used the same synthetic `resource_id`, uses eight standardized feature means as node features, and trains a node-level anomaly-fraction target. `graph/inference.py` inserts the current behavior vector for the requested NHI and returns a sigmoid score.

For a real deployment, replace synthetic resource links with reviewed cloud IAM, resource ownership, role, or service-dependency data. The current telemetry-derived topology is a demonstration graph, not an authoritative access map.

### KL feature-evidence score

Person 1's vector contains standardized features rather than a probability distribution. The current KL implementation softmax-normalizes absolute feature magnitudes and compares them with a uniform feature distribution. It measures whether unusual evidence is concentrated in a few dimensions; it does not measure distance from a learned normal-behavior distribution.

### Discrete SAC

The policy observes twelve numbers: anomaly score, structural score, KL score, aggregate risk score, and eight behavior-vector values. It selects one of four containment actions. Training uses the illustrative reward table in `config.yaml`; it is a one-step contextual response simulator based on synthetic anomaly labels, not a validated long-horizon operational policy. The maximum action probability is displayed as confidence, but is not calibrated real-world effectiveness.

### Digital Twin and remediation

`digital_twin/topology.py` creates cloud service paths and NHI/resource nodes from the telemetry dataset. `DigitalTwin.simulate_action()` works on a graph copy and reports affected nodes, removed edges, blast radius, disruption, recovery estimate, and safety status (`SAFE TO EXECUTE`, `REVIEW REQUIRED`, or `UNSAFE`). Each proposal includes stable before/after fingerprints and a proposal ID. `execute()` verifies that the current graph still matches the reviewed snapshot, rejects repeat execution, and applies that exact stored after-state only when the proposal is safe. Monitoring changes monitoring state and preserves edges; credential revocation changes credential state and preserves edges; micro-segmentation lets the operator select direct outgoing access links for the target; isolation removes all of its direct incoming and outgoing links. No cloud API is invoked. The dashboard's audit database is created at `data/shield.db`.

The Performance page reports measured local pipeline mean, p95, and stage latency for the current app process, alongside saved federated LSTM held-out test metrics. The timings are not a production capacity benchmark. Model quality figures are from the synthetic held-out dataset and should not be presented as production effectiveness.

## Rebuild the included models

The following commands regenerate the demo data and model artifacts:

```powershell
python -m scripts.generate_data
python -m detection.feature_engineering
python -m scripts.train_federated
python -m scripts.evaluate_federated
python -m scripts.train_graphsage
python -m scripts.train_sac
```

Train GraphSAGE before SAC. Review and tune the example SAC reward table and risk/policy thresholds before drawing conclusions from a new run.

## Tests

Run the complete suite from the project root:

```powershell
python -m pytest -q
```

The tests cover Person 1's preprocessing/federated pipeline, Pydantic contracts, real-checkpoint inference, graph construction, Twin simulation, safe execution, audit integrity, and API route contracts.

## Project map

```text
api/                 FastAPI application and JSON endpoints
audit/               SQLite hash-chain event store
dashboard/           Streamlit command center
detection/           LSTM model, preprocessing, inference
digital_twin/        Enterprise topology, impact simulation, action execution
explainability/      Plain-language decision explanation
federated/           Local federated training simulation
graph/               NHI graph construction, GraphSAGE, scorer
integration/         Telemetry loader and Person 1 inference adapter
interfaces/          Shared contract re-exports
models/              Pydantic contracts and trained checkpoints
rl/                  Discrete SAC model and policy adapter
scripts/             Data generation, training, CLI, evaluation
services/            Risk, decision, and orchestration services
tests/               Unit and integrated prototype tests
```

For implementation notes and recommended next work, see `README_FOR_PERSON2.md`.
