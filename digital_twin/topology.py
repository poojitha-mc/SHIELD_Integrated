"""Build a simulated enterprise graph from telemetry identities and resources."""

from __future__ import annotations

import re

import networkx as nx


def _safe_node_id(value: str) -> str:
    """Return a stable, graph-safe ID for a cloud resource."""
    return re.sub(r"[^A-Za-z0-9_-]", "_", str(value))[:80]


def create_topology(telemetry_frame=None) -> nx.DiGraph:
    """Create a graph-backed, explicitly simulated enterprise environment.

    Each NHI connects to resources observed in its telemetry. Resource nodes
    connect to a cloud API, service, and database path so the Digital Twin can
    estimate the affected scope of containment. Production deployments should
    replace telemetry-derived links with authoritative IAM and service maps.
    """
    graph = nx.DiGraph()
    criticality = {"external": 0, "nhi": 1, "resource": 1, "api": 2, "server": 2, "database": 3}
    graph.add_node("INTERNET", kind="external", criticality=criticality["external"], state="healthy")
    for cloud in ("AWS", "Azure", "GCP"):
        api, server, database = f"API_{cloud}", f"SERVER_{cloud}", f"DB_{cloud}"
        graph.add_node(api, kind="api", cloud=cloud, criticality=criticality["api"], state="healthy")
        graph.add_node(server, kind="server", cloud=cloud, criticality=criticality["server"], state="healthy")
        graph.add_node(database, kind="database", cloud=cloud, criticality=criticality["database"], state="healthy")
        graph.add_edges_from((("INTERNET", api), (api, server), (server, database)))

    if telemetry_frame is not None and not telemetry_frame.empty:
        for nhi_id, records in telemetry_frame.groupby("nhi_id", sort=True):
            cloud = str(records["cloud"].iloc[0])
            graph.add_node(str(nhi_id), kind="nhi", cloud=cloud, criticality=criticality["nhi"], state="healthy")
            resources = set()
            if "resource_id" in records:
                resources = {str(value) for value in records["resource_id"].dropna().unique()}
            if not resources:
                graph.add_edge(str(nhi_id), f"API_{cloud}")
            for resource_id in sorted(resources):
                resource = f"RESOURCE_{_safe_node_id(resource_id)}"
                if resource not in graph:
                    graph.add_node(resource, kind="resource", cloud=cloud, criticality=criticality["resource"], state="healthy")
                    graph.add_edge(resource, f"API_{cloud}")
                graph.add_edge(str(nhi_id), resource)
    else:
        # Keep a tiny graph available for standalone Digital Twin examples.
        for nhi_id, cloud in (("NHI_17", "AWS"), ("NHI_09", "Azure"), ("NHI_03", "GCP")):
            graph.add_node(nhi_id, kind="nhi", cloud=cloud, criticality=criticality["nhi"], state="healthy")
            graph.add_edge(nhi_id, f"API_{cloud}")
        graph.nodes["NHI_17"]["state"] = "compromised"
    return graph
