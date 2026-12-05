import streamlit as st
import pandas as pd
from ui.components import (
    render_header, render_complexity_badge, render_route_badge,
    format_latency, format_cost,
)


def render_execution_history(db_manager):
    render_header("Execution History", "Browse and inspect previous query executions")

    col_search, col_complexity, col_route = st.columns([3, 1, 1])

    with col_search:
        search_query = st.text_input("🔍 Search queries", key="history_search", placeholder="Filter by query text...")

    with col_complexity:
        complexity_filter = st.selectbox(
            "Complexity",
            ["All", "low", "medium", "high", "critical"],
            key="history_complexity",
        )

    with col_route:
        route_filter = st.selectbox(
            "Route",
            ["All", "lightweight", "advanced", "rag", "math_tool", "code_tool", "multi_model", "hybrid"],
            key="history_route",
        )

    if "history_page" not in st.session_state:
        st.session_state.history_page = 0

    all_executions = db_manager.get_executions(limit=500)

    if search_query:
        all_executions = [
            ex for ex in all_executions
            if search_query.lower() in ex.get("query", "").lower()
        ]

    if complexity_filter != "All":
        all_executions = [
            ex for ex in all_executions
            if ex.get("complexity_level") == complexity_filter
        ]

    if route_filter != "All":
        all_executions = [
            ex for ex in all_executions
            if ex.get("route_type") == route_filter
        ]

    page_size = 20
    total_results = len(all_executions)
    total_pages = max(1, (total_results + page_size - 1) // page_size)
    if st.session_state.history_page >= total_pages:
        st.session_state.history_page = total_pages - 1
    if st.session_state.history_page < 0:
        st.session_state.history_page = 0
    offset = st.session_state.history_page * page_size

    page_executions = all_executions[offset:offset + page_size]

    st.caption(f"Showing {len(page_executions)} of {total_results} executions (Page {st.session_state.history_page + 1}/{total_pages})")

    if not page_executions:
        st.info("No executions match the current filters.")
        return

    rows = []
    for ex in page_executions:
        rows.append({
            "ID": ex["id"],
            "Timestamp": ex.get("timestamp", "")[:19],
            "Query": (ex["query"][:50] + "...") if len(ex["query"]) > 50 else ex["query"],
            "Complexity": ex.get("complexity_level", "—"),
            "Route": ex.get("route_type", "—"),
            "Model": ex.get("primary_model", "—"),
            "Latency": format_latency(ex.get("total_latency_ms", 0)),
            "Cost": format_cost(ex.get("total_cost_usd", 0)),
            "Verified": "✅" if ex.get("verification_passed") == 1 else ("❌" if ex.get("verification_passed") == 0 else "—"),
            "Success": "✅" if ex.get("success") == 1 else "❌",
        })

    st.dataframe(pd.DataFrame(rows), width="stretch", hide_index=True)

    nav_col1, nav_col2, nav_col3 = st.columns([1, 2, 1])
    with nav_col1:
        if st.button("◀ Previous", disabled=st.session_state.history_page == 0, key="prev_page"):
            st.session_state.history_page -= 1
            st.rerun()
    with nav_col3:
        if st.button("Next ▶", disabled=st.session_state.history_page >= total_pages - 1, key="next_page"):
            st.session_state.history_page += 1
            st.rerun()

    st.markdown("---")
    st.subheader("Execution Details")

    for ex in page_executions:
        query_preview = ex["query"][:60] + "..." if len(ex["query"]) > 60 else ex["query"]
        with st.expander(f"#{ex['id']} — {query_preview}"):
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown("**Query:**")
                st.text(ex["query"])
                st.markdown("**Response:**")
                st.text(ex.get("response", "")[:500])

            with col_b:
                st.markdown("**Execution Info:**")
                st.caption(f"Complexity: {ex.get('complexity_level', 'N/A')}")
                st.caption(f"Task Type: {ex.get('complexity_task_type', 'N/A')}")
                st.caption(f"Route: {ex.get('route_type', 'N/A')}")
                st.caption(f"Model: {ex.get('primary_model', 'N/A')}")
                st.caption(f"Budget Mode: {ex.get('budget_mode', 'N/A')}")
                st.caption(f"Latency: {format_latency(ex.get('total_latency_ms', 0))}")
                st.caption(f"Cost: {format_cost(ex.get('total_cost_usd', 0))}")
                st.caption(f"Model Calls: {ex.get('total_model_calls', 0)}")
                st.caption(f"Tool Calls: {ex.get('total_tool_calls', 0)}")
                st.caption(f"Escalations: {ex.get('escalation_count', 0)}")

                if ex.get("verification_passed") is not None:
                    st.caption(f"Verification: {'Passed ✅' if ex['verification_passed'] else 'Failed ❌'}")
                    if ex.get("quality_assessment"):
                        st.caption(f"Quality Assessment: {ex['quality_assessment']}")
                    if ex.get("verification_confidence") is not None:
                        st.caption(f"Verification Score: {ex['verification_confidence']:.1%}")
                    if ex.get("evidence_coverage") is not None:
                        st.caption(f"Evidence Coverage: {ex['evidence_coverage']:.1%}")
                elif ex.get("quality_assessment"):
                    st.caption(f"Verification: {ex['quality_assessment']}")
                if ex.get("route_rationale"):
                    st.caption(f"Rationale: {ex['route_rationale']}")

            full_execution = db_manager.get_execution_by_id(ex["id"])
            trace = full_execution.get("trace", [])
            if trace:
                st.markdown("**Execution Trace:**")
                for i, entry in enumerate(trace):
                    success_icon = "✅" if entry.get("success") else "❌"
                    st.caption(
                        f"{success_icon} {entry.get('component', '')} → {entry.get('operation', '')} | "
                        f"{format_latency(entry.get('latency_ms', 0))} | "
                        f"{entry.get('tokens_in', 0)} in / {entry.get('tokens_out', 0)} out | "
                        f"{format_cost(entry.get('estimated_cost_usd', 0))}"
                    )

            escalations = full_execution.get("escalations", [])
            if escalations:
                st.markdown("**Escalation History:**")
                for esc in escalations:
                    st.caption(f"🔄 {esc['from_model']} → {esc['to_model']} | Reason: {esc.get('reason', 'N/A')}")

    st.markdown("---")
    if total_results > 0:
        export_data = []
        for ex in all_executions:
            export_data.append({
                "id": ex["id"],
                "timestamp": ex.get("timestamp", ""),
                "query": ex["query"],
                "response": ex.get("response", ""),
                "complexity": ex.get("complexity_level", ""),
                "route": ex.get("route_type", ""),
                "model": ex.get("primary_model", ""),
                "latency_ms": ex.get("total_latency_ms", 0),
                "cost_usd": ex.get("total_cost_usd", 0),
                "verification_passed": ex.get("verification_passed"),
                "verification_confidence": ex.get("verification_confidence"),
                "budget_mode": ex.get("budget_mode", ""),
            })
        csv_data = pd.DataFrame(export_data).to_csv(index=False)
        st.download_button(
            label="📥 Export as CSV",
            data=csv_data,
            file_name="neuroroute_execution_history.csv",
            mime="text/csv",
        )
