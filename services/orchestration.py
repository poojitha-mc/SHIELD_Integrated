"""Coordinate LSTM detection, GraphSAGE/KL risk, SAC decisions, and the Twin."""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from time import perf_counter
from typing import Any, Dict, Optional, Sequence, Union

from audit import AuditStore
from digital_twin import DigitalTwin, create_topology
from explainability import generate_explanation
from graph.inference import GraphSAGEScorer
from integration import RealDataProvider
from models import DecisionResult, NHI, OrchestrationPayload, PipelineState, RiskResult, TelemetryRecord
from rl.policy import SACContainmentPolicy
from services.decision_engine import DecisionEngine
from services.risk_engine import RiskEngine


class ShieldOrchestrator:
    """Run detection, risk assessment, decision, and simulated containment.

    The FastAPI service and Streamlit dashboard share this orchestrator.
    run() returns the stable model pipeline contract. evaluate() adds a Twin
    simulation, and remediate() mutates only the in-memory simulated topology.
    """

    def __init__(
        self,
        data_provider: Optional[RealDataProvider] = None,
        risk_engine: Optional[RiskEngine] = None,
        decision_engine: Optional[DecisionEngine] = None,
        graph_scorer: Optional[GraphSAGEScorer] = None,
        twin: Optional[DigitalTwin] = None,
        audit: Optional[AuditStore] = None,
        use_saved_models: bool = True,
    ) -> None:
        self.data_provider = data_provider or RealDataProvider()
        self.provider = self.data_provider
        self.risk_engine = risk_engine or RiskEngine()
        project_root = Path(__file__).resolve().parents[1]
        graph_path = project_root / "models/graphsage.pt"
        sac_path = project_root / "models/sac_containment.pt"
        self.graph_scorer = graph_scorer
        if self.graph_scorer is None and use_saved_models and graph_path.is_file():
            self.graph_scorer = GraphSAGEScorer(graph_path)
        if decision_engine is None:
            policy = SACContainmentPolicy(sac_path) if use_saved_models and sac_path.is_file() else None
            decision_engine = DecisionEngine(action_policy=policy)
        self.decision_engine = decision_engine
        topology = create_topology(self.data_provider.frame) if self.data_provider.frame is not None else None
        self.twin = twin or DigitalTwin(topology)
        self.audit = audit or AuditStore(project_root / "data/shield.db")
        self.state = PipelineState.IDLE
        self.last_simulation = None
        self.last_explanation: Optional[str] = None
        self.last_risk: Optional[RiskResult] = None
        self.last_decision: Optional[DecisionResult] = None
        self.last_anomaly = None
        self.remediations = 0
        self._assessment_cache: dict[str, tuple[Any, RiskResult, DecisionResult]] = {}
        self._assessment_history: list[dict[str, Any]] = []
        self._simulation_context: Optional[tuple[Any, RiskResult, DecisionResult]] = None
        self._assessment_offsets: dict[str, int] = {}
        self._executed_proposals: set[str] = set()
        self.last_execution: Optional[dict[str, Any]] = None
        self._lock = RLock()
        self._run_in_progress = False
        self._pipeline_errors = 0
        self._performance_samples: list[dict[str, float]] = []

    def run(
        self,
        nhi_id: str,
        records: Optional[Sequence[Union[TelemetryRecord, Dict[str, Any]]]] = None,
        start: int = 0,
    ) -> Dict[str, Any]:
        """Run the measured DETECTING -> ASSESSING_RISK -> DECIDING pipeline.

        State transitions are protected by a reentrant lock because the API
        shares an orchestrator instance across requests. Every successful run
        ends in COMPLETE; failures end in ERROR instead of leaving a transient
        state displayed indefinitely.
        """
        with self._lock:
            total_started = perf_counter()
            timings: dict[str, float] = {}
            self._run_in_progress = True
            try:
                stage_started = perf_counter()
                self.state = PipelineState.DETECTING
                anomaly = self.data_provider.anomaly(nhi_id, records, start=start)
                timings["detection_ms"] = (perf_counter() - stage_started) * 1000

                stage_started = perf_counter()
                self.state = PipelineState.ASSESSING_RISK
                structural_score = self.graph_scorer.score(nhi_id, anomaly.behavior_vector) if self.graph_scorer else None
                risk = self.risk_engine.assess(anomaly, structural_score=structural_score)
                timings["risk_ms"] = (perf_counter() - stage_started) * 1000

                stage_started = perf_counter()
                self.state = PipelineState.DECIDING
                decision = self.decision_engine.decide(risk, anomaly.behavior_vector).model_copy(
                    update={"nhi_id": nhi_id}
                )
                timings["decision_ms"] = (perf_counter() - stage_started) * 1000

                self.last_anomaly, self.last_risk, self.last_decision = anomaly, risk, decision
                self._assessment_cache[nhi_id] = (anomaly, risk, decision)
                self._assessment_offsets[nhi_id] = start
                self.state = PipelineState.COMPLETE
                payload = OrchestrationPayload(
                    state=self.state, anomaly=anomaly, risk=risk, decision=decision
                ).model_dump(mode="json")
                return payload
            except Exception:
                self._pipeline_errors += 1
                self.state = PipelineState.ERROR
                raise
            finally:
                total_ms = (perf_counter() - total_started) * 1000
                timings["total_ms"] = total_ms
                self._performance_samples.append(timings)
                self._run_in_progress = False
                if self.state == PipelineState.COMPLETE:
                    self._assessment_history.append({
                        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                        "nhi_id": nhi_id,
                        "cloud_id": anomaly.cloud_id,
                        "anomaly_score": anomaly.anomaly_score,
                        "risk_score": risk.risk_score,
                        "risk_level": risk.risk_level.value,
                        "policy_action": decision.policy_action,
                        "rl_action": decision.rl_action,
                        "duration_ms": total_ms,
                    })

    def assess(self, nhi_id: str, start: int = 0) -> tuple[Any, RiskResult, DecisionResult]:
        """Return a cached assessment or score the default telemetry window."""
        if nhi_id in self._assessment_cache and self._assessment_offsets.get(nhi_id) == start:
            return self._assessment_cache[nhi_id]
        self.run(nhi_id, start=start)
        return self._assessment_cache[nhi_id]

    def risk(self, nhi_id: str) -> RiskResult:
        """Return an NHI risk contract from the default telemetry window."""
        return self.assess(nhi_id)[1]

    def decision(self, nhi_id: str) -> DecisionResult:
        """Return Zero Trust and SAC decisions for an NHI."""
        return self.assess(nhi_id)[2]

    def entities(self) -> list[NHI]:
        """Build dashboard rows from each available NHI's latest assessment."""
        with self._lock:
            return self._entities_locked()

    def _entities_locked(self) -> list[NHI]:
        previous_state = self.state
        previous_results = (self.last_anomaly, self.last_risk, self.last_decision)
        rows: list[NHI] = []
        for nhi_id in self.data_provider.nhi_ids():
            _, risk, decision = self.assess(nhi_id)
            metadata = self.data_provider.identity_metadata(nhi_id)
            level = risk.risk_level.value
            twin_node = self.twin.current.nodes.get(nhi_id, {})
            twin_state = str(twin_node.get("state", "healthy"))
            containment_status = {
                "healthy": "ACTIVE",
                "monitored": "MONITORED",
                "segmented": "MICRO_SEGMENTED",
                "isolated": "ISOLATED",
                "credential_revoked": "CREDENTIAL_REVOKED",
            }.get(twin_state, twin_state.upper())
            rows.append(NHI(
                nhi_id=nhi_id, type=metadata["type"], cloud=metadata["cloud"],
                status=(
                    containment_status
                    if containment_status != "ACTIVE"
                    else "AT_RISK" if level == "HIGH" else "WATCH" if level == "MEDIUM" else "HEALTHY"
                ),
                containment_status=containment_status,
                trust_level="RESTRICTED" if decision.policy_action == "BLOCK" else "LIMITED" if level == "MEDIUM" else "VERIFIED",
                risk_score=risk.risk_score, last_activity="synthetic demo telemetry",
                current_action=decision.policy_action, privilege=metadata["privilege"],
                resource_sensitivity="HIGH" if risk.structural_score >= 0.7 else "MEDIUM",
                service_criticality="HIGH" if risk.risk_score >= 0.7 else "MEDIUM",
            ))
        transient_states = {PipelineState.DETECTING, PipelineState.ASSESSING_RISK, PipelineState.DECIDING}
        self.state = (
            PipelineState.COMPLETE
            if previous_state in transient_states or (previous_state == PipelineState.IDLE and self._assessment_cache)
            else previous_state
        )
        self.last_anomaly, self.last_risk, self.last_decision = previous_results
        return rows

    def evaluate(
        self,
        nhi_id: Optional[str] = None,
        action: Optional[str] = None,
        records: Optional[Sequence[Union[TelemetryRecord, Dict[str, Any]]]] = None,
        start: int = 0,
        selected_edges: Optional[Sequence[tuple[str, str]]] = None,
    ) -> Dict[str, Any]:
        """Assess an identity and simulate its selected or SAC action."""
        with self._lock:
            return self._evaluate_locked(nhi_id, action, records, start, selected_edges)

    def _evaluate_locked(
        self,
        nhi_id: Optional[str],
        action: Optional[str],
        records: Optional[Sequence[Union[TelemetryRecord, Dict[str, Any]]]],
        start: int,
        selected_edges: Optional[Sequence[tuple[str, str]]],
    ) -> Dict[str, Any]:
        available = self.data_provider.nhi_ids()
        selected_id = nhi_id or (available[0] if available else "NHI_17")
        pipeline = self.run(selected_id, records, start=start)
        assessment = self._assessment_cache[selected_id]
        selected_action = action or pipeline["decision"]["rl_action"]
        self.state = PipelineState.SIMULATING
        twin_result = self.twin.simulate_action(selected_id, selected_action, selected_edges)
        self.last_simulation = twin_result
        self._simulation_context = assessment
        self.state = PipelineState.READY_TO_REMEDIATE
        return {**pipeline, "state": self.state.value, "twin": twin_result.model_dump(mode="json")}

    def discard_simulation(self) -> None:
        """Discard a pending proposal when its UI target/action has changed."""
        with self._lock:
            self.last_simulation = None
            self._simulation_context = None
            self.last_explanation = None
            if self.state == PipelineState.READY_TO_REMEDIATE:
                self.state = PipelineState.COMPLETE if self._assessment_cache else PipelineState.IDLE

    def simulation_assessment(self) -> Optional[tuple[Any, RiskResult, DecisionResult]]:
        """Return the exact detection/risk/decision tuple used for the Twin proposal."""
        with self._lock:
            return self._simulation_context

    def remediate(self) -> Dict[str, Any]:
        """Apply the last safe proposal to the in-memory graph and audit it."""
        with self._lock:
            return self._remediate_locked()

    def _remediate_locked(self) -> Dict[str, Any]:
        if self.last_simulation is None:
            raise ValueError("A successful Digital Twin simulation is required before remediation")
        if self._simulation_context is None:
            raise RuntimeError("Missing assessment context for the simulated action")
        if self.last_simulation.proposal_id in self._executed_proposals:
            raise ValueError("This exact proposal has already been executed")
        anomaly, risk, decision = self._simulation_context
        before_graph = self.twin.current.copy()
        try:
            self.state = PipelineState.REMEDIATING
            graph = self.twin.execute(self.last_simulation)
            self.state = PipelineState.EXPLAINING
            self.last_explanation = generate_explanation(risk, decision, self.last_simulation)
            self.state = PipelineState.AUDITING
            record = self.audit.add("REMEDIATION_EXECUTED", {
                "nhi_id": self.last_simulation.target,
                "proposal_id": self.last_simulation.proposal_id,
                "action": self.last_simulation.action,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "safety": self.last_simulation.safety_status,
                "outcome": "SIMULATED_CONTAINMENT_APPLIED",
                "risk_score": risk.risk_score,
                "anomaly_score": anomaly.anomaly_score,
                "policy_action": decision.policy_action,
                "rl_action": decision.rl_action,
                "removed_edges": self.last_simulation.removed_edges,
                "before_fingerprint": self.last_simulation.before_fingerprint,
                "after_fingerprint": self.last_simulation.after_fingerprint,
            })
        except Exception:
            self.twin.current = before_graph
            self.state = PipelineState.ERROR
            raise
        self.remediations += 1
        self._executed_proposals.add(self.last_simulation.proposal_id)
        self.last_execution = {
            "proposal_id": self.last_simulation.proposal_id,
            "nhi_id": self.last_simulation.target,
            "action": self.last_simulation.action,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "outcome": "SIMULATED_CONTAINMENT_APPLIED",
        }
        self.state = PipelineState.COMPLETE
        return {
            "status": "SIMULATION CONTAINED", "graph": graph,
            "explanation": self.last_explanation, "audit": record,
            "state": self.state.value,
        }

    def run_attack_simulation(self, nhi_id: Optional[str] = None) -> Dict[str, Any]:
        """Evaluate then execute only when the Twin marks the action safe."""
        evaluation = self.evaluate(nhi_id)
        execution = self.remediate() if evaluation["twin"]["safety_status"] == "SAFE TO EXECUTE" else None
        return {**evaluation, "execution": execution}

    def metrics(self) -> Dict[str, Any]:
        """Return counts and mode details shown by the dashboard header."""
        with self._lock:
            if self.data_provider.nhi_ids() and len(self._assessment_cache) < len(self.data_provider.nhi_ids()):
                self._entities_locked()
            # Recover an old Streamlit session that retained an intermediate
            # state across a source-code reload. A synchronous request cannot
            # still be in flight while this locked method is formatting cards.
            if self.state in {PipelineState.DETECTING, PipelineState.ASSESSING_RISK, PipelineState.DECIDING}:
                self.state = PipelineState.COMPLETE if self._assessment_cache else PipelineState.IDLE
            cached_results = list(self._assessment_cache.values())
            return {
                "active_nhis": len(self.data_provider.nhi_ids()),
                "high_risk_nhis": sum(risk.risk_score >= self.risk_engine.high_threshold for _, risk, _ in cached_results),
                # Count identities whose current Zero Trust decision is BLOCK.
                # This is intentionally distinct from the aggregate HIGH-risk band.
                "active_threats": sum(decision.policy_action == "BLOCK" for _, _, decision in cached_results),
                "actions_executed": self.remediations,
                "audit_count": len(self.audit.all()),
                "state": self.state,
                "mode": "Trained models; synthetic telemetry; simulated actions",
            }

    def risk_distribution(self) -> Dict[str, int]:
        """Return current LOW/MEDIUM/HIGH identity counts from model assessments."""
        with self._lock:
            if self.data_provider.nhi_ids() and len(self._assessment_cache) < len(self.data_provider.nhi_ids()):
                self._entities_locked()
            distribution = {"LOW": 0, "MEDIUM": 0, "HIGH": 0}
            for _, risk, _ in self._assessment_cache.values():
                distribution[risk.risk_level.value] += 1
            return distribution

    def assessment(self, nhi_id: str, start: int = 0) -> tuple[Any, RiskResult, DecisionResult]:
        """Return the latest evaluated ten-event window for one identity."""
        with self._lock:
            return self.assess(nhi_id, start)

    def risk_map(self) -> dict[str, dict[str, Any]]:
        """Return latest risk and policy fields keyed by NHI for graph views."""
        with self._lock:
            if self.data_provider.nhi_ids() and len(self._assessment_cache) < len(self.data_provider.nhi_ids()):
                self._entities_locked()
            return {
                nhi_id: {
                    "risk_score": risk.risk_score,
                    "risk_level": risk.risk_level.value,
                    "policy_action": decision.policy_action,
                }
                for nhi_id, (_, risk, decision) in self._assessment_cache.items()
            }

    def recent_assessments(self, limit: int = 5) -> list[dict[str, Any]]:
        """Return recent completed pipeline decisions for the dashboard feed.

        Initial dashboard loading assesses each bundled identity once. Later
        evaluations append fresh entries, so the feed reflects the latest
        actual model and policy outputs rather than example strings.
        """
        if limit < 1:
            raise ValueError("limit must be at least 1")
        if self.data_provider.nhi_ids() and len(self._assessment_cache) < len(self.data_provider.nhi_ids()):
            self.entities()
        with self._lock:
            if self.data_provider.nhi_ids() and len(self._assessment_cache) < len(self.data_provider.nhi_ids()):
                self._entities_locked()
            return [dict(item) for item in reversed(self._assessment_history[-limit:])]

    def performance_metrics(self) -> dict[str, Any]:
        """Summarize measured pipeline latency and completed/failed runs.

        These are local process measurements. They do not include browser or
        network latency and are not a production capacity benchmark.
        """
        with self._lock:
            samples = list(self._performance_samples)
            totals = [sample["total_ms"] for sample in samples]
            ordered = sorted(totals)
            p95_index = max(0, min(len(ordered) - 1, int(0.95 * len(ordered) + 0.999) - 1)) if ordered else 0
            stage_averages = {
                stage: round(sum(sample[stage] for sample in samples if stage in sample) / max(1, sum(stage in sample for sample in samples)), 3)
                for stage in ("detection_ms", "risk_ms", "decision_ms")
            }
            total_seconds = sum(totals) / 1000.0
            return {
                "pipeline_runs": len(samples),
                "successful_runs": len(self._assessment_history),
                "failed_runs": self._pipeline_errors,
                "mean_latency_ms": round(sum(totals) / len(totals), 3) if totals else None,
                "p95_latency_ms": round(ordered[p95_index], 3) if ordered else None,
                "last_latency_ms": round(totals[-1], 3) if totals else None,
                "stage_average_ms": stage_averages,
                "measured_windows_per_second": round(len(totals) / total_seconds, 3) if total_seconds > 0 else None,
                "measurement_scope": "local pipeline processing time; excludes HTTP/browser overhead",
            }
