# Person 2 GraphSAGE and SAC pipeline

## Install and run

From the SHIELD project root, install the requirements and create model
checkpoints in this order:

```powershell
python -m pip install -r requirements.txt
python -m scripts.train_graphsage
python -m scripts.train_sac
```

The first command creates `models/graphsage.pt` from the processed training
features. The second creates `models/sac_containment.pt` using the federated
LSTM, the optional GraphSAGE checkpoint, and the reward table in `config.yaml`.
`ShieldOrchestrator` loads either model when its checkpoint exists. If a
checkpoint is missing, it uses the documented baseline policy for that stage.

## Graph definition

This first graph uses one node per NHI. Two NHIs have an undirected edge when
they used the same `resource_id` in the training split. The eight node features
are the training-only means of Person 1's standardized behavior features. Node
labels come from whether the NHI had an anomalous training event. Labels are
targets only and are excluded from input features.

This relation is suitable for the bundled synthetic data. For deployment,
replace the resource-sharing edge builder with relationships from cloud IAM,
resource ownership, role assignment, or service dependency inventory. Keep the
same graph snapshot contract so the model and pipeline do not need to change.

## SAC definition

The policy observation has 12 values: anomaly, structural, KL, and aggregate
risk scores, followed by Person 1's eight standardized behavior values. Its
four actions are `MONITOR`, `MICRO_SEGMENT`, `ISOLATE`, and
`REVOKE_CREDENTIAL`, in that fixed order. The Zero Trust `BLOCK`/`ALLOW` rule is
kept separately in `DecisionEngine`.

The included training script uses a one-step contextual response simulator.
Reward rows in `config.yaml` are illustrative cost assumptions, not measured
containment outcomes. Change them to match reviewed security and service impact
before treating SAC actions as operational recommendations. Validate the
learned policy against the rule-based policy on held-out scenarios before
enabling it for live response.

## KL score meaning

Person 1's behavior vector is standardized numeric data, not a probability
distribution. The current KL term is therefore explicitly defined as the
normalized divergence of the softmax of absolute feature magnitudes from a
uniform distribution. It measures whether unusual evidence is concentrated
in a few features. It does not estimate divergence from a learned normal
behavior distribution.
