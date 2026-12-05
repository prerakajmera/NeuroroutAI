import os
import tempfile
import streamlit as st

from config import BudgetMode
from ui.components import (
    render_header,
    render_complexity_badge,
    render_route_badge,
    render_status_badge,
    format_latency,
    format_cost,
)


def render_playground(execution_engine, retrieval_engine=None):
    render_header("AI Playground", "Interactive query interface with dynamic routing")

    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        budget_mode = st.selectbox(
            "Budget Mode",
            options=[BudgetMode.ECONOMY, BudgetMode.BALANCED, BudgetMode.QUALITY],
            format_func=lambda m: f"{'💰' if m == BudgetMode.ECONOMY else '⚖️' if m == BudgetMode.BALANCED else '🎯'} {m.value.capitalize()}",
            index=1,
            key="playground_budget_mode",
        )

        confidence_threshold = st.slider(
            "Verification Threshold",
            min_value=0.1,
            max_value=0.95,
            value=0.5,
            step=0.05,
            key="playground_confidence_threshold",
        )

        st.markdown("---")
        st.markdown("### 📄 Document Upload")
        uploaded_file = st.file_uploader(
            "Upload PDF for RAG",
            type=["pdf"],
            key="pdf_upload",
        )

        if uploaded_file and retrieval_engine:
            if f"processed_{uploaded_file.name}" not in st.session_state:
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    try:
                        temp_dir = tempfile.mkdtemp()
                        temp_path = os.path.join(temp_dir, uploaded_file.name)
                        with open(temp_path, "wb") as f:
                            f.write(uploaded_file.read())
                        chunks = retrieval_engine.ingest_document(temp_path, uploaded_file.name)
                        st.session_state[f"processed_{uploaded_file.name}"] = True
                        st.success(f"Processed: {chunks} chunks indexed")
                    except Exception as e:
                        st.error(f"Error processing PDF: {str(e)}")

        if retrieval_engine and retrieval_engine.has_documents():
            doc_summary = retrieval_engine.get_loaded_documents()
            total_chunks = sum(doc_summary.values())
            st.info(f"📚 {total_chunks} chunks across {len(doc_summary)} document(s)")
            for doc_name, count in doc_summary.items():
                st.caption(f"• {doc_name} ({count} chunks)")
            if st.button("🗑️ Clear Documents", key="clear_rag_docs"):
                retrieval_engine.clear_documents()
                for key in list(st.session_state.keys()):
                    if key.startswith("processed_"):
                        del st.session_state[key]
                st.rerun()

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "execution_details" not in st.session_state:
        st.session_state.execution_details = []

    chat_col, details_col = st.columns([3, 2])

    with chat_col:
        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.markdown(msg["content"])

        query = st.chat_input("Ask me anything...")

        if query:
            st.session_state.chat_history.append({"role": "user", "content": query})
            with st.chat_message("user"):
                st.markdown(query)

            with st.chat_message("assistant"):
                with st.spinner("🧠 Analyzing and routing..."):
                    result = execution_engine.execute(
                        query,
                        budget_mode=budget_mode,
                        confidence_threshold=confidence_threshold,
                    )

                if result.success:
                    st.markdown(result.response)
                else:
                    st.error(f"Error: {result.error}")
                    st.markdown(result.response)

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": result.response,
            })
            st.session_state.execution_details.append(result)

    with details_col:
        st.markdown("### 📊 Execution Details")

        if st.session_state.execution_details:
            result = st.session_state.execution_details[-1]

            st.markdown("**Complexity**")
            if result.complexity:
                render_complexity_badge(result.complexity.level)
                st.caption(f"Task: {result.complexity.task_type.value} | Steps: {result.complexity.reasoning_steps}")
                if result.complexity.explanation:
                    st.caption(result.complexity.explanation)

            st.markdown("---")
            st.markdown("**Route**")
            if result.route_plan:
                render_route_badge(result.route_plan.route_type)
                st.caption(f"Model: {result.route_plan.primary_model_id}")
                if result.route_plan.tools:
                    st.caption(f"Tools: {', '.join(result.route_plan.tools)}")
                if result.route_plan.use_rag:
                    render_status_badge("RAG Active", "info")
                if result.route_plan.rationale:
                    st.caption(result.route_plan.rationale)

            if result.sources:
                st.markdown("---")
                st.markdown("**Retrieved Sources**")
                for src in result.sources:
                    st.caption(
                        f"📄 Source {src.get('source_id')}: {src.get('document')} "
                        f"(Page {src.get('page')}, Relevance: {src.get('score', 0):.2f})"
                    )

            st.markdown("---")
            st.markdown("**Verification**")
            if result.verification:
                if result.verification.passed:
                    render_status_badge(
                        f"PASSED ({result.verification.quality_assessment})",
                        "success",
                    )
                else:
                    render_status_badge(
                        f"FAILED ({result.verification.quality_assessment})",
                        "danger",
                    )
                st.caption(f"Method: {result.verification.verification_method}")
                st.caption(f"Verification Score: {result.verification.verification_score:.1%}")
                if result.verification.model_reported_confidence is not None:
                    st.caption(
                        f"Model Self-Reported Confidence: {result.verification.model_reported_confidence:.1%}"
                    )
                else:
                    st.caption("Model Self-Reported Confidence: N/A")
                st.caption(f"Evidence Coverage: {result.verification.evidence_coverage:.1%}")
                if result.verification.issues:
                    for issue in result.verification.issues:
                        st.caption(f"⚠️ {issue}")
            else:
                st.caption("No verification performed")

            st.markdown("---")
            st.markdown("**Performance**")
            st.caption(f"⏱️ Latency: {format_latency(result.total_latency_ms)}")
            st.caption(f"💰 Cost: {format_cost(result.total_cost_usd)} ({result.cost_source})")
            st.caption(f"🔤 Tokens: {result.total_tokens_in} in / {result.total_tokens_out} out")
            st.caption(f"🤖 Model calls: {result.total_model_calls}")
            st.caption(f"🔧 Tool calls: {result.total_tool_calls}")
            st.caption(f"📊 Budget: {result.budget_mode.value}")

            if result.escalation_events:
                st.markdown("---")
                st.markdown("**Escalation History**")
                for event in result.escalation_events:
                    st.caption(f"🔄 Attempt {event.attempt}: {event.from_model} → {event.to_model}")
                    st.caption(f"   Reason: {event.reason}")

            with st.expander("Full Execution Trace"):
                for entry in result.trace:
                    success_icon = "✅" if entry.success else "❌"
                    err_html = f"<br><span style='color:#ef4444;'>Error: {entry.error}</span>" if entry.error else ""
                    st.markdown(f"""
<div class="trace-entry">
    {success_icon} <strong>{entry.component}</strong> → {entry.operation}<br>
    ⏱️ {format_latency(entry.latency_ms)} |
    📥 {entry.tokens_in} tokens in | 📤 {entry.tokens_out} tokens out |
    💰 {format_cost(entry.estimated_cost_usd)}{err_html}
</div>
                    """, unsafe_allow_html=True)
        else:
            st.caption("Send a query to see execution details")
