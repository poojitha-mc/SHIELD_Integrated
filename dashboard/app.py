"""Streamlit command center for the S.H.I.E.L.D. simulated defense pipeline.

All views consume the shared orchestrator contracts. Response execution changes
only the in-memory Digital Twin; it does not enforce controls in a cloud account.
"""


from __future__ import annotations

import html
import json
from pathlib import Path
from typing import Any

import networkx as nx
import plotly.graph_objects as go
import streamlit as st

from explainability import generate_explanation
from models import PipelineState
from services import ShieldOrchestrator


st.set_page_config(
    page_title="S.H.I.E.L.D. | Command Center",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)
st.markdown(
    """
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
#MainMenu, footer {visibility:hidden; height:0}
.stApp {background:radial-gradient(900px 520px at 76% -12%,#142d4a 0%,#091322 46%,#070d17 100%); color:#e9f2ff; font-family:'DM Sans',sans-serif}
.block-container {padding:1.6rem 2.7rem 3rem; max-width:1440px}
[data-testid='stSidebar'] {background:linear-gradient(180deg,#111a29 0%,#0c1421 100%); border-right:1px solid #22334a}
[data-testid='stSidebarHeader'] {display:none!important;height:0!important;min-height:0!important;padding:0!important}
[data-testid='stSidebarCollapseButton'] {display:none!important}
[data-testid='stSidebar'] > div:first-child {padding-top:.15rem!important}
[data-testid='stSidebarUserContent'] {padding-top:.1rem!important}
[data-testid='stSidebar'] [data-testid='stSidebarContent'] {scrollbar-width:none;scrollbar-color:transparent transparent}
[data-testid='stSidebar'] [data-testid='stSidebarContent']::-webkit-scrollbar {display:none;width:0;height:0}
[data-testid='stSidebar'] h1 {font-family:'Space Grotesk',sans-serif!important;letter-spacing:.12em;font-size:1.45rem!important;line-height:1.2!important;margin:0 0 .35rem!important}
[data-testid='stSidebar'] p {font-size:.9rem!important;line-height:1.35!important}
[data-testid='stSidebar'] h1 + p {font-size:.82rem!important;color:#91a2b8!important;line-height:1.35!important}
[data-testid='stSidebar'] .stRadio [role='radiogroup'] {gap:.15rem!important}
[data-testid='stSidebar'] .stRadio label {display:flex;align-items:center;min-height:39px;padding:6px 8px;border-radius:7px;color:#b9c7d8}
[data-testid='stSidebar'] .stRadio label:hover {background:#17263a;color:#fff}
[data-testid='stSidebar'] .stRadio label:has(input:checked) {background:rgba(40,192,232,.12)!important;color:#eaf9ff!important;font-weight:700}
[data-testid='stSidebar'] .stRadio label:has(input:checked) [data-testid='stMarkdownContainer'] {color:#eaf9ff!important}
[data-testid='stSidebar'] .stButton button {height:46px;border:0;border-radius:8px;background:linear-gradient(105deg,#f0525d,#ff6b5e)!important;font-weight:700}
h1,h2,h3 {font-family:'Space Grotesk',sans-serif;color:#f2f7ff}
h1 {font-size:2.5rem!important;letter-spacing:-.04em;margin-bottom:.25rem!important}
h2 {font-size:1.3rem!important;margin-top:1.3rem!important}
.topbar {display:flex;justify-content:space-between;align-items:center;margin-bottom:1.2rem;padding:7px 14px;border:1px solid #1e324a;background:rgba(15,30,48,.68);border-radius:8px}
.operational {color:#55d59a;font-weight:700;font-size:.84rem}.muted{color:#99abc2;font-size:.9rem}
.status-pill {display:inline-block;background:rgba(89,213,154,.12);color:#75dca5;border:1px solid rgba(89,213,154,.28);padding:3px 8px;border-radius:999px;font-size:.72rem;font-weight:700}
.metric-grid {display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;margin:.7rem 0 1.3rem}
.metric-card {background:linear-gradient(145deg,rgba(20,39,62,.96),rgba(13,26,43,.96));border:1px solid #263e5b;border-radius:10px;padding:13px 16px;min-height:96px;min-width:0;display:flex;flex-direction:column}
.metric-card.high-risk .label,.metric-card.high-risk .value {color:#e9b44c}
.metric-card.secondary {background:rgba(14,28,46,.72);border-color:#1f3348}.metric-card.secondary .label {color:#8498b0}.metric-card.secondary .value {font-size:1.55rem}
.label {color:#91a7c0;font-size:.70rem;text-transform:uppercase;letter-spacing:.09em;font-weight:700}.value {font-family:'Space Grotesk';font-size:1.7rem;font-weight:700;color:#f5f9ff;margin-top:6px;line-height:1.2;white-space:normal;overflow-wrap:anywhere}.metric-context {font-size:.75rem;color:#7f94ad;margin-top:4px;padding-top:0}
.eyebrow {font-size:.72rem;letter-spacing:.12em;color:#77d7f6;font-weight:700}.hero .eyebrow {font-size:.66rem}.section-caption {color:#93a9c2;margin:.1rem 0 .8rem;font-size:.9rem}
.hero {padding:20px 24px;margin:1rem 0 1.4rem;background:linear-gradient(105deg,rgba(21,49,77,.82),rgba(16,29,50,.52));border:1px solid #294969;border-radius:12px}.hero-title {font:700 1.9rem 'Space Grotesk';margin-bottom:6px}.hero-copy {color:#aebfd3;max-width:760px}
.panel {padding:18px 20px;background:rgba(14,28,46,.78);border:1px solid #233b58;border-radius:10px;margin:.6rem 0 1rem}.panel p {color:#b9c9dc}
.event-item {padding:10px 0;border-bottom:1px solid #21364f}.event-item:last-child {border-bottom:0}.event-time {font-size:.72rem;color:#7f95ae;display:block;margin-bottom:3px}.event-critical {color:#ff8d92;font-weight:700}.event-normal {color:#82d8f4;font-weight:700}
.xai-summary {padding:20px 24px;margin:10px 0 16px;background:linear-gradient(120deg,rgba(18,39,61,.94),rgba(13,27,45,.88));border:1px solid #284967;border-radius:11px}.xai-summary ul {margin:.8rem 0 0;padding-left:1.25rem}.xai-summary li {color:#d7e7f8;font-size:1rem;line-height:1.55;margin-bottom:.55rem}.xai-summary li:last-child {margin-bottom:0}
@media(max-width:850px){.block-container{padding:1rem}}
</style>
""",
    unsafe_allow_html=True,
)


if "shield" not in st.session_state:
    st.session_state.shield = ShieldOrchestrator()
if "last_eval" not in st.session_state:
    st.session_state.last_eval = None
s: ShieldOrchestrator = st.session_state.shield

PAGES = [
    "Overview", "NHI Monitoring", "Threat Detection", "Enterprise Graph",
    "Risk Analysis", "Zero Trust", "AI Decision Engine", "Digital Twin",
    "Remediation & XAI", "Audit Logs", "Performance",
]
with st.sidebar:
    st.markdown("# S.H.I.E.L.D.\nAutonomous Cyber Resilience Platform")
    page = st.radio("Navigation", PAGES)


def headline() -> dict[str, Any]:
    """Render the persistent, compact status bar and return live counters."""
    metrics = s.metrics()
    st.markdown(
        "<div class='topbar'><div><span class='operational'>● PIPELINE READY</span></div></div>",
        unsafe_allow_html=True,
    )
    return metrics


def metric_cards(metrics: dict[str, Any]) -> None:
    """Show enterprise counters on the overview and inventory pages only."""
    state = metrics["state"].value if isinstance(metrics["state"], PipelineState) else str(metrics["state"])
    cards = [
        ("Active Identities", metrics["active_nhis"], "Identities monitored", ""),
        ("High Risk", metrics["high_risk_nhis"], "Above risk threshold", "high-risk"),
        ("Active Threats", metrics["active_threats"], "Threats detected", ""),
        ("Simulated Actions", metrics["actions_executed"], "Actions simulated", "secondary"),
        ("Pipeline State", state.replace("_", " ").title(), "Current status", "secondary"),
    ]
    markup = "<div class='metric-grid'>" + "".join(
        f"<div class='metric-card {css_class}'><div class='label'>{html.escape(str(label))}</div>"
        f"<div class='value'>{html.escape(str(value))}</div>"
        f"<div class='metric-context'>{html.escape(str(context))}</div></div>"
        for label, value, context, css_class in cards
    ) + "</div>"
    st.markdown(markup, unsafe_allow_html=True)


def choose_assessment(key: str) -> tuple[str, int, Any, Any, Any]:
    """Pick an identity and chronological ten-record window, then assess it."""
    identities = s.data_provider.nhi_ids()
    if not identities:
        st.error("No NHI telemetry is loaded.")
        st.stop()
    selected = st.selectbox("Non-human identity", identities, key=f"{key}_nhi")
    frame = s.data_provider.frame
    event_count = int((frame["nhi_id"].astype(str) == selected).sum()) if frame is not None else 10
    offsets = list(range(0, max(1, event_count - 9), 10))
    start = st.selectbox(
        "Telemetry window (chronological event offset)",
        offsets,
        format_func=lambda offset: f"Events {offset + 1}–{offset + 10}",
        key=f"{key}_offset",
    )
    anomaly, risk, decision = s.assessment(selected, int(start))
    st.session_state.last_assessed_nhi = selected
    st.caption(f"{selected} · {anomaly.cloud_id} · scored from events {int(start) + 1}–{int(start) + 10}.")
    return selected, int(start), anomaly, risk, decision


def component_bar(values: dict[str, float], title: str, colors: list[str] | None = None) -> None:
    """Render bounded score components with a shared 0–1 scale."""
    labels = list(values)
    fig = go.Figure(go.Bar(
        x=labels,
        y=[values[label] for label in labels],
        marker_color=colors or ["#45c7f2"] * len(labels),
        text=[f"{values[label]:.0%}" for label in labels],
        textposition="outside",
        hovertemplate="%{x}: %{y:.1%}<extra></extra>",
    ))
    fig.update_layout(
        title=title, height=340, paper_bgcolor="#101d30", plot_bgcolor="#101d30",
        font_color="#e8f0fa", margin=dict(l=20, r=20, t=50, b=35),
        yaxis=dict(range=[0, 1.12], title="Normalized score", gridcolor="#263c55"),
        xaxis=dict(gridcolor="#263c55"), showlegend=False,
    )
    st.plotly_chart(fig, width="stretch")


def graph_view_state(
    state: dict[str, Any],
    cloud_filter: str = "All clouds",
    focus_node: str | None = None,
) -> dict[str, Any]:
    """Filter a serialized topology by cloud and, optionally, identity paths.

    The identity path includes directed downstream nodes up to four edges from
    the selected NHI (identity -> resource -> API -> server -> database). This
    is a visualization filter only; the Digital Twin's source graph is unchanged.
    """
    graph = nx.DiGraph()
    node_data = {str(node["id"]): dict(node) for node in state["nodes"]}
    graph.add_nodes_from(node_data)
    graph.add_edges_from(
        (str(edge["source"]), str(edge["target"])) for edge in state["edges"]
    )

    allowed = {
        node_id
        for node_id, attributes in node_data.items()
        if cloud_filter == "All clouds"
        or attributes.get("cloud") == cloud_filter
        or attributes.get("kind") == "external"
    }
    filtered = graph.subgraph(allowed).copy()

    if focus_node and focus_node in filtered:
        reached = {focus_node}
        frontier = {focus_node}
        for _ in range(4):
            frontier = {
                neighbor
                for node_id in frontier
                for neighbor in filtered.successors(node_id)
            } - reached
            reached.update(frontier)
        filtered = filtered.subgraph(reached).copy()

    return {
        "nodes": [
            {"id": node_id, **node_data[node_id]}
            for node_id in sorted(filtered.nodes())
        ],
        "edges": [
            {"source": source, "target": target}
            for source, target in sorted(filtered.edges())
        ],
    }


def graph_figure(
    state: dict[str, Any],
    affected_nodes: list[str] | None = None,
    title: str | None = None,
    selected_node: str | None = None,
    risk_map: dict[str, dict[str, Any]] | None = None,
) -> go.Figure:
    """Render a deterministic cloud-and-service layered graph.

    Node columns represent topology roles, while cloud lanes separate AWS,
    Azure, and GCP. The layout is for inspection; it does not infer communities.
    """
    affected = set(affected_nodes or [])
    graph = nx.DiGraph()
    node_data = {str(node["id"]): dict(node) for node in state["nodes"]}
    graph.add_nodes_from(node_data)
    graph.add_edges_from((str(edge["source"]), str(edge["target"])) for edge in state["edges"])
    layer_x = {"external": 0, "nhi": 1, "resource": 2, "api": 3, "server": 4, "database": 5}
    cloud_order = [cloud for cloud in ("AWS", "Azure", "GCP") if any(
        attributes.get("cloud") == cloud for attributes in node_data.values()
    )]
    grouped: dict[tuple[str, str], list[str]] = {}
    for node_id, attributes in node_data.items():
        kind = str(attributes.get("kind", "unknown"))
        cloud = str(attributes.get("cloud", "Shared"))
        grouped.setdefault((cloud, kind), []).append(node_id)
    for members in grouped.values():
        members.sort()
    max_group_size = max((len(members) for members in grouped.values()), default=1)
    lane_gap = max(5.0, max_group_size * 0.34 + 2.0)
    cloud_centers = {
        cloud: (len(cloud_order) - 1) / 2 - index
        for index, cloud in enumerate(cloud_order)
    }
    positions: dict[str, tuple[float, float]] = {}
    for (cloud, kind), members in grouped.items():
        center = cloud_centers.get(cloud, 0.0) * lane_gap
        x = float(layer_x.get(kind, 2))
        for index, node_id in enumerate(members):
            y = center + (index - (len(members) - 1) / 2) * 0.34
            positions[node_id] = (x, y)

    risk_map = risk_map or {}
    edge_x: list[Any] = []
    edge_y: list[Any] = []
    for source, target in graph.edges():
        edge_x.extend([positions[source][0], positions[target][0], None])
        edge_y.extend([positions[source][1], positions[target][1], None])
    node_x, node_y, colors, sizes, hover, line_colors = [], [], [], [], [], []
    for node_id in graph.nodes():
        attributes = node_data[node_id]
        node_state = str(attributes.get("state", "healthy"))
        kind = str(attributes.get("kind", "unknown"))
        level = risk_map.get(node_id, {}).get("risk_level", "LOW")
        state_colors = {
            "compromised": "#ef5350", "isolated": "#9a6bff", "segmented": "#8d6ce8",
            "credential_revoked": "#ef5350", "monitored": "#f5b642", "healthy": None,
        }
        risk_colors = {"HIGH": "#ef5350", "MEDIUM": "#f5b642", "LOW": "#42bd83"}
        color = state_colors.get(node_state) or risk_colors.get(level, "#42bd83")
        if node_id in affected and node_id != selected_node:
            color = "#ff9e42"
        node_x.append(positions[node_id][0]); node_y.append(positions[node_id][1])
        colors.append(color)
        sizes.append(23 if node_id == selected_node else 18 if node_id in affected else 12 if kind == "nhi" else 15)
        line_colors.append("#72ddff" if node_id == selected_node else "#dbeafe")
        risk = risk_map.get(node_id, {})
        hover.append(
            f"<b>{html.escape(node_id)}</b><br>Type: {html.escape(kind)}"
            f"<br>Cloud: {html.escape(str(attributes.get('cloud', '—')))}"
            f"<br>State: {html.escape(node_state)}"
            + (f"<br>Risk: {float(risk['risk_score']):.1%} · {html.escape(level)}" if "risk_score" in risk else "")
            + ("<br>Affected in proposed simulation" if node_id in affected else "")
            + "<extra></extra>"
        )
    figure = go.Figure()
    figure.add_trace(go.Scatter(
        x=edge_x, y=edge_y, mode="lines", line=dict(color="#47627e", width=1.1),
        hoverinfo="none", name="Relationships",
    ))
    figure.add_trace(go.Scatter(
        x=node_x, y=node_y, mode="markers", hovertemplate=hover, name="Graph nodes",
        marker=dict(size=sizes, color=colors, line=dict(color=line_colors, width=1.2)),
    ))
    if selected_node in positions:
        figure.add_trace(go.Scatter(
            x=[positions[selected_node][0]], y=[positions[selected_node][1]],
            mode="text", text=[selected_node], textposition="top center",
            textfont=dict(color="#e9f7ff", size=12), hoverinfo="skip", showlegend=False,
        ))
    max_y = max((position[1] for position in positions.values()), default=0.0)
    min_y = min((position[1] for position in positions.values()), default=0.0)
    layer_names = {
        "external": "External", "nhi": "Identity", "resource": "Resource",
        "api": "API", "server": "Server", "database": "Database",
    }
    figure.update_layout(
        title=title,
        height=max(520, min(1100, int(430 + (max_y - min_y) * 18))),
        margin=dict(l=20, r=20, t=75, b=20),
        paper_bgcolor="#101d30", plot_bgcolor="#101d30", font=dict(color="#e8f0fa"),
        showlegend=False,
        xaxis=dict(visible=False, range=[-0.45, 5.45]),
        yaxis=dict(visible=False, range=[min_y - 1.5, max_y + 2.5]),
        annotations=[
            dict(
                x=float(layer_x[kind]), y=max_y + 1.7, xref="x", yref="y",
                text=label, showarrow=False, font=dict(size=11, color="#9db2ca"),
            )
            for kind, label in layer_names.items()
            if any(attributes.get("kind") == kind for attributes in node_data.values())
        ] + [
            dict(
                x=-0.35, y=cloud_centers[cloud] * lane_gap, xref="x", yref="y",
                text=cloud, showarrow=False, xanchor="right",
                font=dict(size=11, color="#77d7f6"),
            )
            for cloud in cloud_order
            if cloud in cloud_centers
        ],
    )
    return figure


def current_metrics() -> None:
    metric_cards(s.metrics())


def evaluate_overview_window(offsets: list[int]) -> None:
    """Assess the selected window before the next run creates its widgets."""
    nhi_id = st.session_state.overview_nhi
    start = int(st.session_state.overview_offset)
    result = st.session_state.shield.run(nhi_id, start=start)
    st.session_state.last_assessed_nhi = nhi_id
    st.session_state.overview_offset = offsets[(offsets.index(start) + 1) % len(offsets)]
    st.session_state.overview_evaluation_message = (
        f"{nhi_id} · Events {start + 1}–{start + 10}: "
        f"{result['risk']['risk_level']} risk ({result['risk']['risk_score']:.1%}); "
        f"policy {result['decision']['policy_action']}."
    )


metrics = headline()
if page in {"Overview", "NHI Monitoring"}:
    metric_cards(metrics)

if page == "Overview":
    st.markdown(
        "<div class='hero'><div class='eyebrow'>SECURITY COMMAND CENTER</div>"
        "<div class='hero-title'>Cyber resilience, made visible.</div>"
        "<div class='hero-copy'>Monitor identity risks, detect threats, and review recommended security actions across your environment.</div></div>",
        unsafe_allow_html=True,
    )
    replay_controls = st.columns((2, 2, 1), vertical_alignment="bottom")
    identities = s.data_provider.nhi_ids()
    with replay_controls[0]:
        replay_nhi = st.selectbox("Identity to evaluate", identities, key="overview_nhi")
    frame = s.data_provider.frame
    replay_count = int((frame["nhi_id"].astype(str) == replay_nhi).sum()) if frame is not None else 10
    replay_offsets = list(range(0, max(1, replay_count - 9), 10))
    with replay_controls[1]:
        replay_start = st.selectbox(
            "Next ten-event window", replay_offsets,
            format_func=lambda offset: f"Events {offset + 1}–{offset + 10}",
            key="overview_offset",
        )
    with replay_controls[2]:
        st.button(
            "Evaluate window", type="primary", key="overview_evaluate",
            on_click=evaluate_overview_window, args=(replay_offsets,),
        )
    if st.session_state.get("overview_evaluation_message"):
        st.success(st.session_state.overview_evaluation_message)
    distribution = s.risk_distribution()
    st.subheader("Current risk distribution")
    st.caption("Latest aggregate risk assessment cached per identity.")
    chart = go.Figure(go.Bar(
        x=list(distribution), y=list(distribution.values()),
        marker_color=["#42bd83", "#f5b642", "#ef5350"],
        text=list(distribution.values()), textposition="outside",
    ))
    chart.update_layout(height=300, paper_bgcolor="#101d30", plot_bgcolor="#101d30",
                        font_color="#e8f0fa", yaxis_title="Identities", xaxis_title="Risk band")
    st.plotly_chart(chart, width="stretch")
    st.subheader("Priority identities")
    entities = [entity.model_dump() for entity in s.entities() if entity.risk_score >= s.risk_engine.low_threshold]
    st.dataframe(entities, width="stretch", hide_index=True)

elif page == "NHI Monitoring":
    st.title("NHI Monitoring")
    st.caption("Inventory status, current simulated containment status, latest aggregate risk and Zero Trust action.")
    st.dataframe([identity.model_dump() for identity in s.entities()], width="stretch", hide_index=True)

elif page == "Threat Detection":
    st.title("Threat Detection")
    st.markdown("<p class='section-caption'>Review the selected activity window’s anomaly score and compare it with the validation threshold for its cloud.</p>", unsafe_allow_html=True)
    nhi_id, start, anomaly, risk, decision = choose_assessment("threat")
    threshold = anomaly.classification_threshold
    c1, c2, c3 = st.columns(3)
    c1.metric("LSTM anomaly score", f"{anomaly.anomaly_score:.1%}")
    c2.metric("Cloud validation threshold", f"{threshold:.1%}" if threshold is not None else "Not supplied")
    c3.metric("Detection result", "Anomalous" if threshold is not None and anomaly.anomaly_score >= threshold else "Below threshold")
    st.markdown(f"**{nhi_id} · {anomaly.cloud_id} · {risk.risk_level.value} aggregate risk**")
    with st.expander("Telemetry window used by the detector"):
        st.dataframe(s.data_provider.load_window(nhi_id, start), width="stretch", hide_index=True)
    vector_names = ["request count", "failed requests", "data volume", "hour", "privilege level", "geographic variance", "failed request ratio", "data per request"]
    component_bar(dict(zip(vector_names, anomaly.behavior_vector)), "Behavior vector · model input evidence")
    st.caption("The vector contains eight standardized features returned by the trained inference contract; the model anomaly score is compared with the cloud-specific threshold selected from validation data.")

elif page == "Risk Analysis":
    st.title("Risk Analysis")
    st.markdown("<p class='section-caption'>See how unusual behavior, identity connections, and feature patterns contribute to the overall risk score.</p>", unsafe_allow_html=True)
    nhi_id, _, anomaly, risk, _ = choose_assessment("risk")
    weights = (s.risk_engine.anomaly_weight, s.risk_engine.structural_weight, s.risk_engine.kl_weight)
    cols = st.columns(4)
    for column, label, value in zip(cols, ("Behavioral · LSTM", "Structural · GraphSAGE", "KL feature evidence", "Aggregate risk"), (risk.anomaly_score, risk.structural_score, risk.kl_score, risk.risk_score)):
        column.metric(label, f"{value:.1%}")
    st.subheader(f"{nhi_id} · {risk.risk_level.value} risk")
    st.caption(f"Configured weights: LSTM {weights[0]:.0%} · GraphSAGE {weights[1]:.0%} · KL {weights[2]:.0%}. High-risk boundary: {s.risk_engine.high_threshold:.0%}.")
    component_bar({"LSTM contribution": risk.anomaly_score * weights[0], "GraphSAGE contribution": risk.structural_score * weights[1], "KL contribution": risk.kl_score * weights[2], "Total risk": risk.risk_score}, "Weighted contribution to aggregate risk", ["#45c7f2", "#8d76f2", "#f0b14a", "#ef5350"])
    st.info(f"Aggregate score = ({risk.anomaly_score:.3f} × {weights[0]:.2f}) + ({risk.structural_score:.3f} × {weights[1]:.2f}) + ({risk.kl_score:.3f} × {weights[2]:.2f}) = **{risk.risk_score:.3f}**")
    if s.graph_scorer is None:
        st.warning("GraphSAGE checkpoint is unavailable; structural score is the configured baseline for this run.")

elif page == "Enterprise Graph":
    st.title("Enterprise Graph")
    st.markdown("<p class='section-caption'>Synthetic, telemetry-derived prototype topology. Columns show service roles and rows separate clouds; this layout does not infer communities. Hover for node details.</p>", unsafe_allow_html=True)
    identities = s.data_provider.nhi_ids()
    target = st.selectbox("Highlight identity", identities, key="graph_target") if identities else None
    topology = s.twin.state()
    graph_state = {node["id"]: node for node in topology["nodes"]}
    if target and target not in graph_state:
        st.warning("The selected identity is absent from the current simulated graph.")
    cloud_values = sorted({
        str(node["cloud"]) for node in topology["nodes"] if node.get("cloud")
    })
    filters = st.columns((1, 1))
    with filters[0]:
        selected_cloud = st.selectbox("Cloud filter", ["All clouds", *cloud_values], key="graph_cloud")
    with filters[1]:
        graph_scope = st.selectbox(
            "Graph scope",
            ["Full topology", "Selected identity paths (up to 4 hops)"],
            key="graph_scope",
        )
    focus = target if graph_scope.startswith("Selected identity") else None
    visible_topology = graph_view_state(topology, selected_cloud, focus)
    if focus and target not in {node["id"] for node in visible_topology["nodes"]}:
        st.warning("The selected identity is outside the chosen cloud filter. Select its cloud or choose All clouds.")
    st.caption(
        f"Showing {len(visible_topology['nodes'])} of {len(topology['nodes'])} nodes · "
        f"{len(visible_topology['edges'])} of {len(topology['edges'])} directed relationships. "
        "NHI colors show the latest aggregate risk band."
    )
    st.plotly_chart(
        graph_figure(
            visible_topology, selected_node=target,
            title="Current simulated enterprise topology", risk_map=s.risk_map(),
        ),
        width="stretch",
    )
    st.markdown("**Legend:** green low risk / healthy · amber medium risk or affected · red high risk / credential revoked · purple segmented or isolated · cyan outline selected identity.")
    with st.expander("How this prototype graph is generated"):
        st.markdown(
            "Each NHI is connected to the distinct `resource_id` values observed in its synthetic telemetry. "
            "Each resource connects to its cloud API; each cloud has a fixed `API → server → database` path, "
            "and a shared `INTERNET → API` edge. If an identity has no resource ID, it connects directly to its cloud API. "
            "The topology is a reproducible prototype input for impact simulation, not an authoritative IAM or service map. "
            "The counts above are calculated from the current graph at runtime and may change with the dataset."
        )

elif page == "Zero Trust":
    st.title("Zero Trust Policy")
    st.markdown("<p class='section-caption'>A deterministic policy guard evaluates aggregate risk and the cloud validation anomaly threshold. Its BLOCK/ALLOW result is separate from the AI containment recommendation.</p>", unsafe_allow_html=True)
    nhi_id, _, anomaly, risk, decision = choose_assessment("zero_trust")
    diagnostics = s.decision_engine.policy_diagnostics(risk)
    a, b = st.columns(2)
    a.metric("Policy enforcement decision", decision.policy_action)
    b.metric("Aggregate risk", f"{risk.risk_score:.1%}")
    checks = [
        {"Policy check": "Aggregate risk threshold", "Observed": f"{risk.risk_score:.3f}", "Threshold": f"{diagnostics['risk_threshold']:.3f}", "Matched": diagnostics["risk_threshold_met"]},
        {"Policy check": "Cloud LSTM validation threshold", "Observed": f"{anomaly.anomaly_score:.3f}", "Threshold": f"{diagnostics['anomaly_threshold']:.3f}", "Matched": diagnostics["anomaly_threshold_met"]},
    ]
    st.dataframe(checks, width="stretch", hide_index=True)
    reasons = diagnostics["block_reasons"]
    if reasons:
        st.error("BLOCK because: " + " ".join(reasons))
    else:
        st.success("ALLOW: neither configured hard-block condition was met.")

elif page == "AI Decision Engine":
    st.title("AI Decision Engine")
    st.markdown("<p class='section-caption'>The SAC actor ranks four containment actions from the model state. The score is the selected action probability and is not calibrated confidence.</p>", unsafe_allow_html=True)
    nhi_id, _, anomaly, risk, decision = choose_assessment("ai_decision")
    policy = s.decision_engine.action_policy
    if policy is not None and hasattr(policy, "action_probabilities"):
        probabilities = policy.action_probabilities(risk, anomaly.behavior_vector)
        mode = "Trained SAC checkpoint"
    else:
        probabilities = None
        mode = "Deterministic fallback policy (SAC checkpoint unavailable)"
    c1, c2, c3 = st.columns(3)
    c1.metric("Recommended containment", decision.rl_action.replace("_", " "))
    c2.metric("SAC action probability" if probabilities is not None else "Fallback confidence", f"{decision.confidence:.1%}")
    c3.metric("Policy model", "SAC" if policy is not None else "Fallback")
    st.caption(mode + f" · Zero Trust rule currently says **{decision.policy_action}** for {nhi_id}.")
    if probabilities is not None:
        component_bar(probabilities, "SAC action probabilities", ["#45c7f2" if action == decision.rl_action else "#53708e" for action in probabilities])
    else:
        st.warning("The SAC checkpoint is unavailable in this run. The displayed recommendation uses the deterministic fallback rule and does not include an SAC probability ranking.")

elif page == "Digital Twin":
    st.title("Digital Twin — Simulate before Execute")
    st.markdown("<p class='section-caption'>The Twin copies the current simulated topology, applies the proposed action to that copy, estimates impact, and permits execution only when the exact proposal is safe.</p>", unsafe_allow_html=True)
    identities = s.data_provider.nhi_ids()
    if not identities:
        st.error("No identity telemetry is available.")
        st.stop()
    preferred_target = st.session_state.get("last_assessed_nhi")
    if preferred_target is None and s.last_simulation is not None:
        preferred_target = s.last_simulation.target
    default_index = identities.index(preferred_target) if preferred_target in identities else 0
    target = st.selectbox("Target non-human identity", identities, index=default_index, key="twin_target")
    anomaly, risk, decision = s.assessment(target)
    actions = ["MONITOR", "REVOKE_CREDENTIAL", "MICRO_SEGMENT", "ISOLATE"]
    action = st.selectbox("Containment action", actions, index=actions.index(decision.rl_action), key="twin_action")
    selected_edges: list[tuple[str, str]] = []
    edge_options: list[tuple[str, str]] = []
    if action == "MICRO_SEGMENT":
        edge_options = [(target, str(neighbor)) for neighbor in sorted(s.twin.current.successors(target))]
        selected_edges = st.multiselect(
            "Access paths to micro-segment",
            edge_options,
            default=edge_options,
            format_func=lambda edge: f"{edge[0]} → {edge[1]}",
            key="twin_microsegment_edges",
            help="Select only the target identity’s direct outgoing links to remove. Shared services and unrelated graph links remain connected.",
        )
        if not edge_options:
            st.info("This identity has no direct outgoing access links to micro-segment.")
        elif not selected_edges:
            st.info("Select at least one direct access path before simulating micro-segmentation.")
    recommendation = (
        f"Current model recommendation for **{target}**: "
        f"**{decision.rl_action.replace('_', ' ')}** · risk {risk.risk_score:.1%} "
        f"({risk.risk_level.value}) · policy {decision.policy_action}."
    )
    st.warning(recommendation)
    pending = st.session_state.get("last_eval")
    pending_removed = {tuple(edge) for edge in pending.get("twin", {}).get("removed_edges", [])} if pending else set()
    selection_changed = action == "MICRO_SEGMENT" and pending_removed != set(selected_edges)
    if pending and (pending.get("twin", {}).get("target") != target or pending.get("twin", {}).get("action") != action or selection_changed):
        s.discard_simulation()
        st.session_state.last_eval = None
        pending = None
    if st.button("Simulate selected action", type="primary", key="simulate_action", disabled=action == "MICRO_SEGMENT" and not selected_edges):
        st.session_state.last_eval = s.evaluate(
            target,
            action,
            selected_edges=selected_edges if action == "MICRO_SEGMENT" else None,
        )
        pending = st.session_state.last_eval
    if not pending:
        st.subheader("Current simulated topology")
        st.plotly_chart(graph_figure(s.twin.state(), title="Current topology", selected_node=target, risk_map=s.risk_map()), width="stretch")
    else:
        twin_result = pending["twin"]
        current_fingerprint = s.twin._fingerprint(s.twin.state())
        proposal_current = current_fingerprint == twin_result["before_fingerprint"]
        already_executed = s.last_execution is not None and s.last_execution["proposal_id"] == twin_result["proposal_id"]
        st.markdown(f"### {html.escape(twin_result['safety_status'])} · {html.escape(twin_result['action'].replace('_', ' '))}")
        st.write(twin_result["review_reason"])
        summary_items = [
            ("Affected nodes", len(twin_result["affected_nodes"]), None),
            ("Blast radius", f"{twin_result['blast_radius']:.1%}",
             f"Impact level: {twin_result['blast_radius_level']}"),
            ("Service disruption", f"{twin_result['service_disruption']:.1%}",
             f"Disruption level: {twin_result['disruption_level']}"),
            ("Recovery estimate", twin_result["predicted_recovery"], None),
            ("Current graph", "Unchanged" if proposal_current else "Changed", None),
        ]
        with st.container(horizontal=True, wrap=False, gap="large", key="twin_summary"):
            for label, value, detail in summary_items:
                with st.container(width=300):
                    st.metric(label, value)
                    if detail:
                        st.caption(detail)
        st.caption("Scroll horizontally to view all simulation details.")
        before_col, after_col = st.columns(2)
        with before_col:
            st.plotly_chart(graph_figure(twin_result["before_state"], title="Current topology (unchanged)", selected_node=target, risk_map=s.risk_map()), width="stretch")
        with after_col:
            st.plotly_chart(graph_figure(twin_result["after_state"], twin_result["affected_nodes"], "Proposed topology (simulation copy)", target, s.risk_map()), width="stretch")
        st.markdown("**Predicted changes**")
        st.write({
            "target": target,
            "action": twin_result["action"],
            "affected_nodes": twin_result["affected_nodes"],
            "removed_access_edges": twin_result["removed_edges"],
            "proposal_id": twin_result["proposal_id"][:16],
        })
        if twin_result["action"] == "MONITOR":
            st.caption("Monitoring marks the identity monitored and preserves its connections.")
        elif twin_result["action"] == "REVOKE_CREDENTIAL":
            st.caption("Credential revocation changes the simulated credential state; topology connections remain visible in this graph-only prototype.")
        elif twin_result["action"] == "MICRO_SEGMENT":
            st.caption("Micro-segmentation removes this identity’s direct outgoing access paths while preserving unrelated graph relationships.")
        else:
            st.caption("Isolation removes all direct incoming and outgoing identity connections; the downstream service nodes remain in the topology.")
        if already_executed:
            st.success("This exact proposal has already been applied to the simulated topology.")
        elif not proposal_current:
            st.warning("The topology has changed since this simulation. Run it again before any execution.")
        else:
            allowed = twin_result["safety_status"] == "SAFE TO EXECUTE"
            if not allowed:
                st.warning("Execution is disabled because the safety assessment requires review or marks the action unsafe.")
            if st.button("Execute safe simulated remediation", disabled=not allowed, key="execute_remediation"):
                result = s.remediate()
                st.session_state.last_eval = None
                st.success(f"{result['status']} · {target} · {action.replace('_', ' ')}. Audit event recorded.")
                st.rerun()

elif page == "Remediation & XAI":
    st.title("Remediation & Explainable AI")
    st.markdown("<p class='section-caption'>See what looked unusual, why an action was suggested, and what the simulation expects to happen.</p>", unsafe_allow_html=True)
    twin_result = s.last_simulation
    assessment = s.simulation_assessment()
    if twin_result is None or assessment is None:
        st.info("Run a Digital Twin simulation to create an explanation tied to a real proposal.")
    else:
        _, risk, decision = assessment
        st.subheader(f"{twin_result.target} · {twin_result.action.replace('_', ' ')}")
        explanation_items = []
        for line in generate_explanation(risk, decision, twin_result).splitlines():
            label, detail = line.split(": ", 1)
            explanation_items.append(
                f"<li><strong>{html.escape(label)}:</strong> {html.escape(detail)}</li>"
            )
        explanation_markup = (
            "<div class='xai-summary'><div class='eyebrow'>WHY THIS ACTION WAS SUGGESTED</div>"
            f"<ul>{''.join(explanation_items)}</ul></div>"
        )
        st.markdown(explanation_markup, unsafe_allow_html=True)
        st.caption("This is an estimate from the project’s simulated environment; it does not change a real identity or service.")

elif page == "Audit Logs":
    st.title("Audit Logs")
    verified = s.audit.verify()
    (st.success if verified else st.error)("Hash chain verified" if verified else "Audit integrity check failed")
    rows = s.audit.all()
    st.caption(f"{len(rows)} recorded audit events · simulated actions only")
    st.dataframe(rows, width="stretch", hide_index=True)

elif page == "Performance":
    st.title("Pipeline Performance")
    st.markdown("<p class='section-caption'>Process timings are measured around actual local pipeline calls. Model-quality results below are the saved federated LSTM test-set evaluation, not live request latency.</p>", unsafe_allow_html=True)
    performance = s.performance_metrics()
    c = st.columns(5)
    c[0].metric("Pipeline runs", performance["pipeline_runs"])
    c[1].metric("Successful", performance["successful_runs"])
    c[2].metric("Failed", performance["failed_runs"])
    c[3].metric("Mean latency", f"{performance['mean_latency_ms']:.1f} ms" if performance["mean_latency_ms"] is not None else "No runs")
    c[4].metric("P95 latency", f"{performance['p95_latency_ms']:.1f} ms" if performance["p95_latency_ms"] is not None else "No runs")
    st.caption(performance["measurement_scope"])
    stages = performance["stage_average_ms"]
    st.subheader("Measured stage latency")
    stage_values = {name.replace("_ms", "").replace("_", " ").title(): value for name, value in stages.items()}
    if performance["last_latency_ms"] is not None:
        stage_values["Full pipeline (last)"] = performance["last_latency_ms"]
    if any(value > 0 for value in stage_values.values()):
        labels = list(stage_values)
        stage_chart = go.Figure(go.Bar(x=labels, y=[stage_values[label] for label in labels], marker_color="#45c7f2", text=[f"{stage_values[label]:.1f} ms" for label in labels], textposition="outside"))
        stage_chart.update_layout(height=330, paper_bgcolor="#101d30", plot_bgcolor="#101d30", font_color="#e8f0fa", yaxis_title="Milliseconds", margin=dict(t=25, b=20))
        st.plotly_chart(stage_chart, width="stretch")
    else:
        st.info("No pipeline call has been timed in this application session yet. Evaluate an identity to populate live timing metrics.")
    report_path = Path(__file__).resolve().parents[1] / "results/federated_test_metrics.json"
    if report_path.is_file():
        with report_path.open("r", encoding="utf-8") as file:
            report = json.load(file)
        test = report["test_metrics"]
        st.subheader("Federated LSTM test-set quality")
        st.caption(f"Saved evaluation over {report['window_count']:,} held-out telemetry windows using per-cloud validation thresholds; these are offline model metrics.")
        cols = st.columns(5)
        for column, label, key in zip(cols, ("Accuracy", "Precision", "Recall", "F1", "ROC AUC"), ("accuracy", "precision", "recall", "f1", "roc_auc")):
            column.metric(label, f"{test[key]:.1%}")
        st.write("Confusion matrix [actual normal, actual anomalous] × [predicted normal, predicted anomalous]")
        st.dataframe(test["confusion_matrix"], width="stretch", hide_index=True)
        with st.expander("Per-cloud held-out results"):
            st.dataframe([{"cloud": cloud, **scores} for cloud, scores in report.get("per_cloud_test_metrics", {}).items()], width="stretch", hide_index=True)
    else:
        st.warning("Saved federated test metrics report was not found.")
