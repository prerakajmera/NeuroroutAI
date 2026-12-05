import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
from ui.components import render_header, render_metric_card, format_latency, format_cost


def render_dashboard(db_manager):
    render_header("Dashboard", "Real-time overview of NeuroRoute AI performance")

    summary = db_manager.get_analytics_summary()

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        render_metric_card(
            "Total Queries",
            str(summary["total_queries"]),
            color="primary",
        )

    with col2:
        render_metric_card(
            "Avg Latency",
            format_latency(summary["avg_latency"]),
            color="info",
        )

    with col3:
        render_metric_card(
            "Total Cost (Est.)",
            format_cost(summary["total_cost"]),
            delta="Estimated API costs",
            color="warning",
        )

    with col4:
        avg_conf = summary["avg_verification_confidence"]
        render_metric_card(
            "Avg Verification Score",
            f"{avg_conf:.1%}" if avg_conf else "N/A",
            delta=f"Pass rate: {summary['verification_pass_rate']:.0%}" if summary["total_queries"] > 0 else "",
            color="success",
        )

    st.markdown("---")

    if summary["total_queries"] == 0:
        st.info("🚀 No queries processed yet. Head over to the AI Playground to get started!")
        return

    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("Model Usage Distribution")
        model_data = summary["model_usage_distribution"]
        if model_data:
            fig = px.pie(
                values=list(model_data.values()),
                names=list(model_data.keys()),
                color_discrete_sequence=px.colors.qualitative.Set2,
                hole=0.4,
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                height=300,
                margin=dict(t=20, b=20, l=20, r=20),
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("No model usage data yet")

    with col_right:
        st.subheader("Route Distribution")
        route_data = summary["route_distribution"]
        if route_data:
            fig = px.pie(
                values=list(route_data.values()),
                names=list(route_data.keys()),
                color_discrete_sequence=px.colors.qualitative.Pastel,
                hole=0.4,
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                height=300,
                margin=dict(t=20, b=20, l=20, r=20),
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("No routing data yet")

    col_left2, col_right2 = st.columns(2)

    with col_left2:
        st.subheader("Latency Over Time")
        latency_data = db_manager.get_latency_history(limit=50)
        if latency_data:
            df = pd.DataFrame(latency_data).sort_values("id", ascending=True).reset_index(drop=True)
            fig = go.Figure()
            fig.add_trace(go.Scatter(
                x=list(range(1, len(df) + 1)),
                y=df["total_latency_ms"],
                mode="lines+markers",
                line=dict(color="#6366f1", width=2),
                marker=dict(size=4),
                name="Latency (ms)",
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                height=280,
                margin=dict(t=20, b=40, l=60, r=20),
                xaxis_title="Query #",
                yaxis_title="Latency (ms)",
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("No latency data yet")

    with col_right2:
        st.subheader("Cost Per Query")
        cost_data = db_manager.get_cost_history(limit=50)
        if cost_data:
            df = pd.DataFrame(cost_data).sort_values("id", ascending=True).reset_index(drop=True)
            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=list(range(1, len(df) + 1)),
                y=df["total_cost_usd"],
                marker_color="#f59e0b",
                name="Cost (USD)",
            ))
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                height=280,
                margin=dict(t=20, b=40, l=60, r=20),
                xaxis_title="Query #",
                yaxis_title="Cost (USD)",
            )
            st.plotly_chart(fig, width="stretch")
        else:
            st.caption("No cost data yet")

    st.markdown("---")
    st.subheader("Recent Executions")
    recent = db_manager.get_recent_executions(limit=10)
    if recent:
        rows = []
        for ex in recent:
            rows.append({
                "Query": (ex["query"][:60] + "...") if len(ex["query"]) > 60 else ex["query"],
                "Complexity": ex.get("complexity_level", "N/A"),
                "Route": ex.get("route_type", "N/A"),
                "Model": ex.get("primary_model", "N/A"),
                "Latency": format_latency(ex.get("total_latency_ms", 0)),
                "Cost": format_cost(ex.get("total_cost_usd", 0)),
                "Verified": "✅" if ex.get("verification_passed") == 1 else ("❌" if ex.get("verification_passed") == 0 else "—"),
            })
        st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)
    else:
        st.caption("No executions yet")
