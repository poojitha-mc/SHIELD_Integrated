"""FastAPI endpoints for the integrated S.H.I.E.L.D. prototype."""

from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from models import TelemetryRecord
from services import ShieldOrchestrator

app = FastAPI(
    title="S.H.I.E.L.D. Security Prototype",
    version="1.0.0",
    description="Federated LSTM, GraphSAGE, KL risk, SAC containment, and Digital Twin simulation.",
)
orchestrator = ShieldOrchestrator()


class EvaluationRequest(BaseModel):
    """Optional caller-supplied window for an evaluation; otherwise demo CSV is used."""

    nhi_id: str = "nhi_0001"
    action: Optional[str] = None
    selected_edges: Optional[list[tuple[str, str]]] = None
    records: Optional[list[TelemetryRecord]] = Field(default=None, min_length=10, max_length=10)
    start: int = Field(default=0, ge=0)


def _http_error(error: Exception) -> HTTPException:
    """Translate invalid identity/action/window values into an HTTP 400."""
    return HTTPException(status_code=400, detail=str(error))


@app.get("/health")
def health() -> dict:
    """Report model artifacts and input mode available in this process."""
    return {
        "status": "operational",
        "mode": "trained_models_with_synthetic_demo_data",
        "models": {
            "federated_lstm": orchestrator.data_provider.checkpoint_path.is_file(),
            "graphsage": orchestrator.graph_scorer is not None,
            "sac": orchestrator.decision_engine.action_policy is not None,
        },
        "version": app.version,
    }


@app.get("/entities")
def entities() -> list[dict]:
    """Return identity summaries with current model-derived risk scores."""
    try:
        return [entity.model_dump(mode="json") for entity in orchestrator.entities()]
    except (KeyError, ValueError, RuntimeError) as error:
        raise _http_error(error) from error


@app.get("/telemetry/{nhi_id}")
def telemetry(nhi_id: str, start: int = 0) -> dict:
    """Return the ten synthetic records used by the selected demo assessment."""
    try:
        return {"nhi_id": nhi_id, "records": orchestrator.data_provider.load_window(nhi_id, start)}
    except (KeyError, ValueError, RuntimeError) as error:
        raise _http_error(error) from error


@app.get("/risk/{nhi_id}")
def risk(nhi_id: str) -> dict:
    """Run and return aggregate risk for an identity."""
    try:
        return orchestrator.risk(nhi_id).model_dump(mode="json")
    except (KeyError, ValueError, RuntimeError) as error:
        raise _http_error(error) from error


@app.get("/decision/{nhi_id}")
def decision(nhi_id: str) -> dict:
    """Run and return the Zero Trust and SAC response."""
    try:
        return orchestrator.decision(nhi_id).model_dump(mode="json")
    except (KeyError, ValueError, RuntimeError) as error:
        raise _http_error(error) from error


@app.get("/graph")
def graph() -> dict:
    """Return current Digital Twin topology."""
    return orchestrator.twin.state()


@app.post("/simulate/event")
def simulate_event(request: EvaluationRequest = EvaluationRequest()) -> dict:
    """Assess an identity and simulate the SAC or requested response."""
    try:
        records = [record.model_dump() for record in request.records] if request.records else None
        return orchestrator.evaluate(request.nhi_id, request.action, records, request.start, request.selected_edges)
    except (KeyError, ValueError, RuntimeError) as error:
        raise _http_error(error) from error


@app.post("/evaluate-action")
def evaluate_action(request: EvaluationRequest) -> dict:
    """Compatibility endpoint used by the dashboard's Digital Twin controls."""
    return simulate_event(request)


@app.post("/remediate")
def remediate() -> dict:
    """Execute the previous simulation only when the twin marked it safe."""
    try:
        return orchestrator.remediate()
    except (ValueError, RuntimeError) as error:
        raise _http_error(error) from error


@app.post("/run-attack-simulation")
def attack(request: EvaluationRequest = EvaluationRequest()) -> dict:
    """Run assessment and safe in-memory containment as one demonstration."""
    try:
        result = orchestrator.evaluate(request.nhi_id, request.action, request.records, request.start, request.selected_edges)
        execution = orchestrator.remediate() if result["twin"]["safety_status"] == "SAFE TO EXECUTE" else None
        return {**result, "execution": execution}
    except (KeyError, ValueError, RuntimeError) as error:
        raise _http_error(error) from error


@app.get("/audit")
def audit() -> dict:
    """Return the hash-chained audit log and its verification status."""
    return {"records": orchestrator.audit.all(), "integrity_valid": orchestrator.audit.verify()}


@app.get("/metrics")
def metrics() -> dict:
    """Return current service counts and pipeline status."""
    return orchestrator.metrics()
