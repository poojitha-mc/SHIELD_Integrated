"""Integration tests for the trained models, API contract, and Digital Twin."""

from __future__ import annotations

from fastapi import HTTPException

from api.main import EvaluationRequest, evaluate_action, health
from audit import AuditStore
from digital_twin import DigitalTwin, create_topology
from services.orchestration import ShieldOrchestrator


def test_real_model_pipeline_emits_dashboard_contract():
    orchestrator = ShieldOrchestrator()
    payload = orchestrator.run("nhi_0001", start=0)
    assert set(payload) == {"state", "anomaly", "risk", "decision"}
    assert payload["state"] == "COMPLETE"
    assert payload["anomaly"]["nhi_id"] == "nhi_0001"
    assert len(payload["anomaly"]["behavior_vector"]) == 8
    assert 0 <= payload["risk"]["risk_score"] <= 1
    assert payload["decision"]["rl_action"] in orchestrator.decision_engine.ACTIONS
    assert payload["decision"]["nhi_id"] == "nhi_0001"


def test_twin_simulates_without_mutation_and_audits_safe_execution(tmp_path):
    orchestrator = ShieldOrchestrator(audit=AuditStore(tmp_path / "audit.sqlite"))
    initial_edges = orchestrator.twin.current.number_of_edges()
    evaluation = orchestrator.evaluate("nhi_0001", "MONITOR", start=0)
    assert evaluation["twin"]["action"] == "MONITOR"
    assert orchestrator.twin.current.number_of_edges() == initial_edges
    result = orchestrator.remediate()
    assert result["status"] == "SIMULATION CONTAINED"
    assert orchestrator.twin.current.nodes["nhi_0001"]["state"] == "monitored"
    assert orchestrator.audit.verify()
    assert len(orchestrator.audit.all()) == 1


def test_graph_topology_contains_telemetry_nhis_and_resources():
    provider_orchestrator = ShieldOrchestrator()
    graph = create_topology(provider_orchestrator.data_provider.frame)
    assert "nhi_0001" in graph
    assert any(graph.nodes[node]["kind"] == "resource" for node in graph.neighbors("nhi_0001"))
    twin = DigitalTwin(graph)
    proposal = twin.simulate_action("nhi_0001", "MICRO_SEGMENT")
    assert proposal.target == "nhi_0001"
    assert proposal.before_state["edges"] != proposal.after_state["edges"]


def test_api_health_and_evaluation_contract():
    status = health()
    assert status["models"] == {"federated_lstm": True, "graphsage": True, "sac": True}
    payload = evaluate_action(EvaluationRequest(nhi_id="nhi_0001", action="MONITOR"))
    assert {"anomaly", "risk", "decision", "twin", "state"} <= payload.keys()
    assert payload["twin"]["action"] == "MONITOR"


def test_api_rejects_unknown_identity():
    try:
        evaluate_action(EvaluationRequest(nhi_id="missing-nhi", action="MONITOR"))
    except HTTPException as error:
        assert error.status_code == 400
    else:
        raise AssertionError("Unknown identities should be rejected")
