import streamlit as st

from config import BASE_DIR, get_api_key, validate_config
from tools.calculator import Calculator
from tools.code_executor import CodeExecutor
from ui.components import render_header, render_status_badge


def render_model_management(model_registry, retrieval_engine=None):
    render_header("Model Management", "Configure and monitor AI model components")

    config_warnings = validate_config()
    if config_warnings:
        for warning in config_warnings:
            st.warning(warning)

    env_path = BASE_DIR / ".env"
    if not env_path.exists():
        st.info(f"Create `{env_path}` (copied from `.env.example`) with your API keys, then click Refresh Model Availability.")

    st.subheader("🔑 API Configuration Status")
    col1, col2, col3 = st.columns(3)

    with col1:
        if get_api_key("groq"):
            render_status_badge("GROQ: Configured", "success")
        else:
            render_status_badge("GROQ: Not Configured", "danger")

    with col2:
        if get_api_key("gemini"):
            render_status_badge("GEMINI: Configured", "success")
        else:
            render_status_badge("GEMINI: Not Configured", "danger")

    with col3:
        if get_api_key("openai"):
            render_status_badge("OPENAI: Configured", "success")
        else:
            render_status_badge("OPENAI: Not Configured", "warning")

    st.markdown("---")

    if st.button("🔄 Refresh Model Availability", key="refresh_models"):
        with st.spinner("Checking model availability..."):
            model_registry.check_availability(reload_from_env=True)
        st.success("Model availability updated!")
        st.rerun()

    st.subheader("📋 Registered Models")

    all_configs = model_registry.get_all_configs()
    for model_id, config in all_configs.items():
        with st.expander(f"{'🟢' if config.is_available else '🔴'} {model_id}", expanded=config.is_available):
            col_a, col_b = st.columns(2)

            with col_a:
                st.markdown(f"**Provider:** {config.provider.upper()}")
                st.markdown(f"**Model Name:** `{config.model_name}`")
                st.markdown(f"**Tier:** {config.tier.value.capitalize()}")
                st.markdown(f"**Max Tokens:** {config.max_tokens:,}")

            with col_b:
                if config.is_available:
                    render_status_badge("Available", "success")
                else:
                    render_status_badge("Unavailable", "danger")

                st.markdown(f"**Input Cost:** ${config.cost_per_1k_input_tokens:.5f}/1K tokens")
                st.markdown(f"**Output Cost:** ${config.cost_per_1k_output_tokens:.5f}/1K tokens")

                if config.avg_latency_ms > 0:
                    st.markdown(f"**Avg Latency:** {config.avg_latency_ms:.0f}ms")

            st.markdown("**Capabilities:**")
            caps_text = " • ".join([f"`{cap}`" for cap in config.capabilities])
            st.markdown(caps_text)

    st.markdown("---")
    st.subheader("🧩 Active Components")

    comp_col1, comp_col2, comp_col3 = st.columns(3)
    with comp_col1:
        rag_ok = False
        try:
            from rag.document_processor import PYPDF_AVAILABLE
            rag_ok = PYPDF_AVAILABLE
        except Exception:
            rag_ok = False
        if rag_ok:
            render_status_badge("RAG Engine: Ready", "success")
        else:
            render_status_badge("RAG Engine: Degraded", "warning")
        if retrieval_engine:
            backend = retrieval_engine._vector_store.backend_name.upper()
            count = retrieval_engine._vector_store.document_count()
            st.caption(f"Backend: {backend} | {count} chunks indexed")
        else:
            st.caption("PDF upload, embedding, vector search")
    with comp_col2:
        calc_ok = False
        try:
            calc_ok = bool(Calculator().evaluate("2+2").get("success"))
        except Exception:
            calc_ok = False
        render_status_badge("Calculator: Ready" if calc_ok else "Calculator: Error", "success" if calc_ok else "danger")
        st.caption("SymPy symbolic & safe numerical math")
    with comp_col3:
        code_ok = False
        try:
            safe_flag, _ = CodeExecutor().is_safe("print(1 + 1)")
            code_ok = safe_flag
        except Exception:
            code_ok = False
        render_status_badge("Code Executor: Ready" if code_ok else "Code Executor: Error", "success" if code_ok else "danger")
        st.caption("AST-validated sandboxed Python subprocess")
