"""Digital Twin simulator for impact review before simulated containment."""

from __future__ import annotations

import hashlib
import json
from typing import Optional, Sequence

import networkx as nx

from .models import TwinResult
from .topology import create_topology


class DigitalTwin:
    """Simulate actions against a graph copy and mutate only on safe execution.

    This prototype changes only its in-memory topology. It never calls cloud
    APIs, revokes real credentials, or applies network controls.
    """

    ACTIONS = {"MICRO_SEGMENT", "ISOLATE", "MONITOR", "REVOKE_CREDENTIAL"}

    def __init__(
        self,
        topology: Optional[nx.DiGraph] = None,
        safe_disruption_threshold: float = 0.20,
        review_disruption_threshold: float = 0.45,
    ) -> None:
        """Create an in-memory Twin from the supplied enterprise topology.

        The graph is copied on construction. The thresholds classify simulated
        service impact; only proposals below the safe threshold are executable.
        """
        if not 0.0 <= safe_disruption_threshold < review_disruption_threshold <= 1.0:
            raise ValueError("Safety thresholds must satisfy 0 <= safe < review <= 1")
        self.current = topology.copy() if topology is not None else create_topology()
        self.original = self.current.copy()
        self.safe_disruption_threshold = safe_disruption_threshold
        self.review_disruption_threshold = review_disruption_threshold
        self._executed_proposals: set[str] = set()

    def state(self, graph: Optional[nx.DiGraph] = None) -> dict:
        """Serialize current or proposed topology into dashboard/API form."""
        selected = self.current if graph is None else graph
        return {
            "nodes": [
                {"id": str(node), **attributes}
                for node, attributes in sorted(selected.nodes(data=True), key=lambda item: str(item[0]))
            ],
            "edges": [
                {"source": str(source), "target": str(target)}
                for source, target in sorted(selected.edges(), key=lambda item: (str(item[0]), str(item[1])))
            ],
        }

    @staticmethod
    def _fingerprint(state: dict) -> str:
        """Hash a canonical serialized topology for stale-proposal detection."""
        canonical = json.dumps(state, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @staticmethod
    def _graph_from_state(state: dict) -> nx.DiGraph:
        """Rebuild a directed graph from a simulator-produced state payload."""
        graph = nx.DiGraph()
        for node in state["nodes"]:
            attributes = dict(node)
            node_id = str(attributes.pop("id"))
            graph.add_node(node_id, **attributes)
        graph.add_edges_from((str(edge["source"]), str(edge["target"])) for edge in state["edges"])
        return graph

    def simulate_action(
        self,
        target: str,
        action: str,
        selected_edges: Optional[Sequence[tuple[str, str]]] = None,
    ) -> TwinResult:
        """Estimate containment impact without changing the current graph."""
        if target not in self.current:
            raise ValueError(f"Unknown target identity: {target}")
        normalized_action = action.upper()
        if normalized_action not in self.ACTIONS:
            raise ValueError(f"Unsupported action: {normalized_action}")

        before = self.current.copy()
        after = before.copy()
        affected = {target}
        removed_edges: list[tuple[str, str]] = []
        if normalized_action == "MICRO_SEGMENT":
            # Restrict selected direct egress paths. When no subset is given,
            # contain every direct path for this identity only.
            candidates = {(str(target), str(neighbor)) for neighbor in before.successors(target)}
            requested = candidates if selected_edges is None else {
                (str(source), str(destination)) for source, destination in selected_edges
            }
            if not requested.issubset(candidates):
                raise ValueError("Micro-segmentation edges must be direct outgoing links from the target")
            removed_edges = sorted(requested)
            affected.update(neighbor for _, neighbor in removed_edges)
            after.remove_edges_from(removed_edges)
            after.nodes[target]["state"] = "segmented"
        elif selected_edges:
            raise ValueError("selected_edges can only be supplied for MICRO_SEGMENT")
        elif normalized_action == "ISOLATE":
            affected.update(nx.ancestors(before, target))
            affected.update(nx.descendants(before, target))
            removed_edges = sorted(
                [(str(source), str(target)) for source, _ in before.in_edges(target)]
                + [(str(target), str(destination)) for _, destination in before.out_edges(target)]
            )
            after.remove_edges_from(removed_edges)
            after.nodes[target]["state"] = "isolated"
        elif normalized_action == "MONITOR":
            after.nodes[target]["state"] = "monitored"
        elif normalized_action == "REVOKE_CREDENTIAL":
            after.nodes[target]["state"] = "credential_revoked"

        affected = sorted(affected)
        denominator = max(1, len(before.nodes) - 1)
        radius = min(1.0, len(affected) / denominator)
        # Normalize impact against service/resource criticality rather than
        # identity-node count, so a large directory cannot hide a critical path.
        service_kinds = {"resource", "api", "server", "database"}
        service_total = sum(
            float(attrs.get("criticality", 1))
            for _, attrs in before.nodes(data=True)
            if attrs.get("kind") in service_kinds
        )
        affected_service = sum(
            float(before.nodes[node].get("criticality", 1))
            for node in affected
            if node in before and before.nodes[node].get("kind") in service_kinds
        )
        disruption = min(1.0, affected_service / max(1.0, service_total))
        blast_level = "LOW" if radius <= 0.25 else "MEDIUM" if radius <= 0.5 else "HIGH"
        disruption_level = "LOW" if disruption <= 0.2 else "MEDIUM" if disruption <= 0.45 else "HIGH"
        if disruption <= self.safe_disruption_threshold:
            safety = "SAFE TO EXECUTE"
            review_reason = "Estimated service impact is within the configured automatic-execution limit."
        elif disruption <= self.review_disruption_threshold:
            safety = "REVIEW REQUIRED"
            review_reason = "Estimated service impact exceeds the automatic-execution limit and needs human review."
        else:
            safety = "UNSAFE"
            review_reason = "Estimated service impact exceeds the configured maximum; execution is blocked."
        before_state, after_state = self.state(before), self.state(after)
        before_fingerprint = self._fingerprint(before_state)
        after_fingerprint = self._fingerprint(after_state)
        proposal_id = hashlib.sha256(
            f"{before_fingerprint}|{target}|{normalized_action}|{after_fingerprint}".encode("utf-8")
        ).hexdigest()
        return TwinResult(
            target=target,
            action=normalized_action,
            affected_nodes=affected,
            blast_radius=round(radius, 4),
            blast_radius_level=blast_level,
            service_disruption=round(disruption, 4),
            disruption_level=disruption_level,
            safety_status=safety,
            proposal_id=proposal_id,
            predicted_recovery="< 2 minutes" if disruption <= 0.2 else "5-10 minutes" if disruption <= 0.45 else "> 10 minutes",
            before_state=before_state,
            after_state=after_state,
            removed_edges=removed_edges,
            before_fingerprint=before_fingerprint,
            after_fingerprint=after_fingerprint,
            review_reason=review_reason,
        )

    def execute(self, result: TwinResult) -> dict:
        """Apply a previously simulated safe action to the in-memory graph."""
        if result.safety_status != "SAFE TO EXECUTE":
            raise ValueError(f"Simulation cannot be automatically executed: {result.safety_status}")
        if result.target not in self.current:
            raise ValueError(f"Simulation target no longer exists: {result.target}")
        if result.action not in self.ACTIONS:
            raise ValueError(f"Unsupported simulated action: {result.action}")
        expected_proposal_id = hashlib.sha256(
            f"{result.before_fingerprint}|{result.target}|{result.action}|{result.after_fingerprint}".encode("utf-8")
        ).hexdigest()
        if expected_proposal_id != result.proposal_id:
            raise ValueError("Simulation proposal identity check failed")
        if result.proposal_id in self._executed_proposals:
            raise ValueError("This exact simulation proposal has already been executed")
        current_state = self.state()
        if self._fingerprint(current_state) != result.before_fingerprint:
            raise ValueError("Enterprise topology changed after simulation; run the simulation again before execution")
        if self._fingerprint(result.after_state) != result.after_fingerprint:
            raise ValueError("Simulation result failed its topology integrity check")
        # Apply the exact after-state that was reviewed, rather than recomputing
        # an action against a potentially different graph.
        self.current = self._graph_from_state(result.after_state)
        self._executed_proposals.add(result.proposal_id)
        return self.state()
