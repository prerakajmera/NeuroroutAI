import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
from config import MODEL_CONFIGS, ModelTier, validate_config
from tracking.db_manager import DatabaseManager
from models.registry import ModelRegistry
from tools.calculator import Calculator
from tools.code_executor import CodeExecutor
from rag.document_processor import DocumentProcessor
from rag.embeddings import EmbeddingEngine
from rag.vector_store import VectorStore
from rag.retrieval import RetrievalEngine
from core.preprocessor import InputPreprocessor
from core.complexity_analyzer import ComplexityAnalyzer
from core.budget_manager import BudgetManager
from core.routing_engine import RoutingEngine
from core.verification_engine import VerificationEngine
from core.escalation_engine import EscalationEngine
from core.execution_engine import ExecutionEngine
from ui.components import setup_page_config, apply_custom_css
from ui.dashboard import render_dashboard
from ui.playground import render_playground
from ui.routing_visualizer import render_routing_visualizer
from ui.model_management import render_model_management
from ui.analytics_page import render_analytics
from ui.execution_history import render_execution_history


@st.cache_resource
def initialize_database():
    return DatabaseManager()


@st.cache_resource
def initialize_registry():
    registry = ModelRegistry(MODEL_CONFIGS)
    registry.check_availability()
    return registry


@st.cache_resource
def initialize_rag():
    doc_processor = DocumentProcessor()
    embedding_engine = EmbeddingEngine()
    vector_store = VectorStore(embedding_engine.dimension)
    retrieval_engine = RetrievalEngine(doc_processor, embedding_engine, vector_store)
    return retrieval_engine


@st.cache_resource
def initialize_tools():
    calculator = Calculator()
    code_executor = CodeExecutor()
    return calculator, code_executor


def initialize_engine(_registry, _db_manager, _retrieval_engine, _calculator, _code_executor):
    preprocessor = InputPreprocessor()

    lightweight_model = _registry.get_best_model_for_tier(ModelTier.LIGHTWEIGHT)
    complexity_analyzer = ComplexityAnalyzer(lightweight_model=lightweight_model)

    budget_manager = BudgetManager()
    routing_engine = RoutingEngine(_registry, budget_manager)
    verification_engine = VerificationEngine(_registry, _calculator)
    escalation_engine = EscalationEngine(_registry, budget_manager)

    execution_engine = ExecutionEngine(
        model_registry=_registry,
        budget_manager=budget_manager,
        db_manager=_db_manager,
        preprocessor=preprocessor,
        complexity_analyzer=complexity_analyzer,
        routing_engine=routing_engine,
        verification_engine=verification_engine,
        escalation_engine=escalation_engine,
        retrieval_engine=_retrieval_engine,
        calculator=_calculator,
        code_executor=_code_executor,
    )

    return execution_engine


def main():
    setup_page_config()
    apply_custom_css()

    db_manager = initialize_database()
    registry = initialize_registry()
    retrieval_engine = initialize_rag()
    calculator, code_executor = initialize_tools()

    if "execution_engine" not in st.session_state:
        st.session_state.execution_engine = initialize_engine(
            registry, db_manager, retrieval_engine, calculator, code_executor
        )

    execution_engine = st.session_state.execution_engine

    with st.sidebar:
        st.markdown("""
<div style="text-align: center; padding: 1rem 0;">
    <h1 style="font-size: 1.5rem; margin: 0;">🧠 NeuroRoute AI</h1>
    <p style="color: #94a3b8; font-size: 0.8rem; margin: 0;">Self-Optimizing AI Inference</p>
</div>
        """, unsafe_allow_html=True)

        st.markdown("---")

        page = st.radio(
            "Navigation",
            [
                "📊 Dashboard",
                "🤖 AI Playground",
                "🔀 Routing Visualizer",
                "⚙️ Model Management",
                "📈 Analytics",
                "📋 Execution History",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")

        available_count = len(registry.get_available_models())
        total_count = len(registry.get_all_configs())
        status_dot = "🟢" if available_count > 0 else "🔴"
        st.caption(f"{status_dot} Models: {available_count}/{total_count} available")

        if available_count == 0:
            st.warning("No live model providers active. Add API keys to `.env` and refresh in Model Management.")

        for warning in validate_config():
            if "No LLM API keys" not in warning:
                st.warning(warning)

        if retrieval_engine.has_documents():
            doc_count = retrieval_engine._vector_store.document_count()
            st.caption(f"📚 Documents: {doc_count} chunks indexed")

    if page == "📊 Dashboard":
        render_dashboard(db_manager)
    elif page == "🤖 AI Playground":
        render_playground(execution_engine, retrieval_engine)
    elif page == "🔀 Routing Visualizer":
        render_routing_visualizer(db_manager)
    elif page == "⚙️ Model Management":
        render_model_management(registry, retrieval_engine)
    elif page == "📈 Analytics":
        render_analytics(db_manager, execution_engine, registry)
    elif page == "📋 Execution History":
        render_execution_history(db_manager)


if __name__ == "__main__":
    main()
