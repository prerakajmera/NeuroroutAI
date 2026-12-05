import networkx as nx
import graphviz
import streamlit as st

from ui.components import render_header, format_latency, format_cost


def build_execution_graph(execution: dict) -> nx.DiGraph:
    nx_graph = nx.DiGraph()

    query_preview = execution["query"][:40] + "..." if len(execution["query"]) > 40 else execution["query"]
    nx_graph.add_node(
        "input",
        label=f"Input\n{query_preview}",
        shape="box",
        fillcolor="#1e3a5f",
        color="#3b82f6",
    )

    complexity = execution.get("complexity_level") or "unknown"
    task_type = execution.get("complexity_task_type") or "unknown"
    complexity_color = {
        "low": "#166534",
        "medium": "#1e3a5f",
        "high": "#78350f",
        "critical": "#7f1d1d",
    }.get(complexity, "#1a1d23")
    nx_graph.add_node(
        "complexity",
        label=f"Complexity\n{complexity.upper()} | {task_type}",
        shape="box",
        fillcolor=complexity_color,
        color="#64748b",
    )

    route_type = execution.get("route_type") or "unknown"
    nx_graph.add_node(
        "route",
        label=f"Route Decision\n{route_type.upper()}",
        shape="diamond",
        fillcolor="#312e81",
        color="#6366f1",
    )

    nx_graph.add_edge("input", "complexity")
    nx_graph.add_edge("complexity", "route")

    last_node = "route"
    trace = execution.get("trace", [])
    escalations = execution.get("escalations", [])
    escalation_idx = 0

    for idx, entry in enumerate(trace):
        component = entry.get("component", "")
        operation = entry.get("operation", "")
        success = bool(entry.get("success", True))
        latency = format_latency(entry.get("latency_ms", 0))

        if component in ("preprocessor", "complexity_analyzer", "routing_engine"):
            continue

        node_id = f"step_{idx}_{component}"

        if component == "rag":
            fill = "#166534" if success else "#7f1d1d"
            label = f"RAG Retrieval\n{operation} ({latency})"
            nx_graph.add_node(node_id, label=label, shape="box", fillcolor=fill, color="#3b82f6")
            nx_graph.add_edge(last_node, node_id)
            last_node = node_id
        elif component == "math_tool":
            fill = "#166534" if success else "#7f1d1d"
            label = f"Calculator\n{operation} ({latency})"
            nx_graph.add_node(node_id, label=label, shape="box", fillcolor=fill, color="#f59e0b")
            nx_graph.add_edge(last_node, node_id)
            last_node = node_id
        elif component == "code_tool":
            fill = "#166534" if success else "#7f1d1d"
            label = f"Code Executor\n{operation} ({latency})"
            nx_graph.add_node(node_id, label=label, shape="box", fillcolor=fill, color="#a855f7")
            nx_graph.add_edge(last_node, node_id)
            last_node = node_id
        elif component == "model":
            if operation in ("escalated_inference", "failover_inference") and escalation_idx < len(escalations):
                esc = escalations[escalation_idx]
                esc_node = f"escalation_{escalation_idx}"
                esc_reason = esc.get("reason", "")[:32]
                esc_title = "Failover" if operation == "failover_inference" else f"Escalation #{escalation_idx + 1}"
                nx_graph.add_node(
                    esc_node,
                    label=f"{esc_title}\n{esc['from_model']} -> {esc['to_model']}\n{esc_reason}",
                    shape="box",
                    fillcolor="#78350f",
                    color="#f59e0b",
                )
                nx_graph.add_edge(last_node, esc_node)
                last_node = esc_node
                model_label = esc["to_model"]
                escalation_idx += 1
            else:
                model_label = execution.get("primary_model") or "model"

            fill = "#1e1b4b" if success else "#7f1d1d"
            nx_graph.add_node(
                node_id,
                label=f"Model: {model_label}\n{operation} ({latency})",
                shape="box",
                fillcolor=fill,
                color="#818cf8",
            )
            nx_graph.add_edge(last_node, node_id)
            last_node = node_id
        elif component == "verification":
            fill = "#166534" if success else "#7f1d1d"
            status_txt = "PASSED" if success else "FAILED"
            nx_graph.add_node(
                node_id,
                label=f"Verification ({operation})\n{status_txt} ({latency})",
                shape="box",
                fillcolor=fill,
                color="#22c55e" if success else "#ef4444",
            )
            nx_graph.add_edge(last_node, node_id)
            last_node = node_id

    if last_node == "route":
        model_name = execution.get("primary_model") or "unknown"
        nx_graph.add_node(
            "model_fallback",
            label=f"Model\n{model_name}",
            shape="box",
            fillcolor="#1e1b4b",
            color="#818cf8",
        )
        nx_graph.add_edge(last_node, "model_fallback")
        last_node = "model_fallback"

    response_preview = execution["response"][:40] + "..." if len(execution["response"]) > 40 else execution["response"]
    overall_success = bool(execution.get("success", True))
    output_color = "#166534" if overall_success else "#7f1d1d"
    nx_graph.add_node(
        "output",
        label=f"Final Response\n{response_preview}",
        shape="box",
        fillcolor=output_color,
        color="#22c55e" if overall_success else "#ef4444",
    )
    nx_graph.add_edge(last_node, "output")

    return nx_graph


def to_graphviz(nx_graph: nx.DiGraph) -> graphviz.Digraph:
    graph = graphviz.Digraph(format="svg")
    graph.attr(rankdir="TB", bgcolor="transparent", fontcolor="#f1f5f9")
    graph.attr("node", fontname="Inter, Helvetica, Arial", fontsize="11", style="filled", fontcolor="#f1f5f9")
    graph.attr("edge", color="#64748b", fontcolor="#94a3b8", fontsize="9")

    for node_id, attrs in nx_graph.nodes(data=True):
        graph.node(
            node_id,
            attrs.get("label", node_id),
            shape=attrs.get("shape", "box"),
            fillcolor=attrs.get("fillcolor", "#1a1d23"),
            color=attrs.get("color", "#64748b"),
        )

    for src, dst in nx_graph.edges():
        graph.edge(src, dst)

    return graph


def render_routing_visualizer(db_manager):
    render_header("Routing Visualizer", "Visual execution flow for each query")

    executions = db_manager.get_executions(limit=50)

    if not executions:
        st.info("No executions to visualize yet. Run some queries in the AI Playground first.")
        return

    execution_options = {
        f"#{ex['id']} - {ex['query'][:50]}{'...' if len(ex['query']) > 50 else ''}": ex["id"]
        for ex in executions
    }

    selected_label = st.selectbox("Select an execution to visualize:", list(execution_options.keys()))
    selected_id = execution_options[selected_label]

    execution = db_manager.get_execution_by_id(selected_id)

    if not execution:
        st.error("Execution not found")
        return

    nx_graph = build_execution_graph(execution)
    gv_graph = to_graphviz(nx_graph)

    st.graphviz_chart(gv_graph, width="stretch")

    st.caption(
        f"Execution DAG: {nx_graph.number_of_nodes()} stages, {nx_graph.number_of_edges()} transitions"
    )
    if execution.get("route_rationale"):
        st.info(f"Routing Rationale: {execution['route_rationale']}")

    st.markdown("---")
    st.subheader("Execution Trace Details")

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Total Latency", format_latency(execution.get("total_latency_ms", 0)))
    with col2:
        st.metric("Total Cost", format_cost(execution.get("total_cost_usd", 0)))
    with col3:
        st.metric("Model Calls", execution.get("total_model_calls", 0))
    with col4:
        st.metric("Tool Calls", execution.get("total_tool_calls", 0))

    trace = execution.get("trace", [])
    if trace:
        st.markdown("#### Step-by-Step Trace")
        for i, entry in enumerate(trace):
            success_icon = "✅" if entry.get("success", True) else "❌"
            with st.expander(f"{success_icon} Step {i+1}: {entry.get('component', 'unknown')} → {entry.get('operation', 'unknown')}"):
                col_a, col_b, col_c = st.columns(3)
                with col_a:
                    st.caption(f"Latency: {format_latency(entry.get('latency_ms', 0))}")
                with col_b:
                    st.caption(f"Tokens: {entry.get('tokens_in', 0)} in / {entry.get('tokens_out', 0)} out")
                with col_c:
                    st.caption(f"Cost: {format_cost(entry.get('estimated_cost_usd', 0))}")
                if entry.get("error"):
                    st.error(f"Error: {entry['error']}")
