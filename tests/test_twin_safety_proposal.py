"""Behavioral checks for deterministic Digital Twin proposals and guardrails."""

import networkx as nx
import pytest

from digital_twin import DigitalTwin


def connected_graph() -> nx.DiGraph:
    """Create an NHI with an incoming trust link and a downstream service path."""
    graph = nx.DiGraph()
    graph.add_node("peer", kind="nhi", criticality=1, state="healthy")
    graph.add_node("nhi", kind="nhi", criticality=1, state="healthy")
    graph.add_node("resource", kind="resource", criticality=1, state="healthy")
    graph.add_node("api", kind="api", criticality=2, state="healthy")
    graph.add_node("server", kind="server", criticality=2, state="healthy")
    graph.add_node("database", kind="database", criticality=3, state="healthy")
    graph.add_edges_from([
        ("peer", "nhi"), ("nhi", "resource"), ("resource", "api"),
        ("api", "server"), ("server", "database"),
    ])
    return graph


def test_actions_have_distinct_and_scoped_effects():
    topology = connected_graph()
    twin = DigitalTwin(topology)
    original_edges = set(topology.edges())

    monitor = twin.simulate_action("nhi", "MONITOR")
    assert set((edge["source"], edge["target"]) for edge in monitor.after_state["edges"]) == original_edges
    assert next(node for node in monitor.after_state["nodes"] if node["id"] == "nhi")["state"] == "monitored"
    assert set(twin.current.edges()) == original_edges

    revoke = twin.simulate_action("nhi", "REVOKE_CREDENTIAL")
    assert set((edge["source"], edge["target"]) for edge in revoke.after_state["edges"]) == original_edges
    assert next(node for node in revoke.after_state["nodes"] if node["id"] == "nhi")["state"] == "credential_revoked"

    segment = twin.simulate_action("nhi", "MICRO_SEGMENT")
    segment_edges = {(edge["source"], edge["target"]) for edge in segment.after_state["edges"]}
    assert ("nhi", "resource") not in segment_edges
    assert ("peer", "nhi") in segment_edges
    assert ("resource", "api") in segment_edges

    isolate = twin.simulate_action("nhi", "ISOLATE")
    isolate_edges = {(edge["source"], edge["target"]) for edge in isolate.after_state["edges"]}
    assert ("peer", "nhi") not in isolate_edges
    assert ("nhi", "resource") not in isolate_edges
    assert set(isolate.affected_nodes) > set(segment.affected_nodes)


def test_simulation_is_repeatable_and_executes_exact_after_snapshot():
    twin = DigitalTwin(connected_graph())
    first = twin.simulate_action("nhi", "MONITOR")
    second = twin.simulate_action("nhi", "MONITOR")
    assert first.proposal_id == second.proposal_id
    assert first.after_fingerprint == second.after_fingerprint
    assert twin._fingerprint(twin.state()) == first.before_fingerprint

    actual = twin.execute(first)
    assert actual == first.after_state
    assert twin._fingerprint(actual) == first.after_fingerprint
    with pytest.raises(ValueError, match="already been executed"):
        twin.execute(first)


def test_micro_segmentation_can_select_only_one_target_access_path():
    graph = connected_graph()
    graph.add_node("second-resource", kind="resource", criticality=1, state="healthy")
    graph.add_edge("nhi", "second-resource")
    twin = DigitalTwin(graph)
    proposal = twin.simulate_action("nhi", "MICRO_SEGMENT", [("nhi", "resource")])
    remaining_edges = {(edge["source"], edge["target"]) for edge in proposal.after_state["edges"]}
    assert ("nhi", "resource") not in remaining_edges
    assert ("nhi", "second-resource") in remaining_edges
    assert proposal.removed_edges == [("nhi", "resource")]


def test_modified_proposal_identity_is_rejected():
    twin = DigitalTwin(connected_graph())
    proposal = twin.simulate_action("nhi", "MONITOR")
    proposal.action = "REVOKE_CREDENTIAL"
    with pytest.raises(ValueError, match="identity check"):
        twin.execute(proposal)


def test_stale_or_high_impact_proposals_cannot_execute():
    twin = DigitalTwin(connected_graph())
    proposal = twin.simulate_action("nhi", "MONITOR")
    twin.current.add_node("new-service", kind="database", criticality=3, state="healthy")
    with pytest.raises(ValueError, match="topology changed"):
        twin.execute(proposal)

    high_impact_twin = DigitalTwin(connected_graph())
    isolate = high_impact_twin.simulate_action("nhi", "ISOLATE")
    assert isolate.safety_status == "UNSAFE"
    with pytest.raises(ValueError, match="cannot be automatically executed"):
        high_impact_twin.execute(isolate)
