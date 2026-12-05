from contextlib import contextmanager
from datetime import datetime
from unittest.mock import MagicMock

import app
from config import (
    BudgetMode,
    ComplexityAssessment,
    ComplexityLevel,
    EscalationEvent,
    ExecutionResult,
    ModelTier,
    RoutePlan,
    RouteType,
    TaskType,
    TraceEntry,
    VerificationResult,
    VerificationStrategy,
)
from models.registry import ModelRegistry
from tracking.db_manager import DatabaseManager
from ui import analytics_page, components, dashboard, execution_history, model_management, playground, routing_visualizer
from tests.conftest import StubModelAdapter


class DummyColumn:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False


class SessionStateDict(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value

    def __delattr__(self, name):
        try:
            del self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc


class DummyStreamlit:
    def __init__(self):
        self.session_state = SessionStateDict()
        self.sidebar = DummyColumn()

    def set_page_config(self, **kwargs):
        pass

    def markdown(self, *args, **kwargs):
        pass

    def subheader(self, *args, **kwargs):
        pass

    def header(self, *args, **kwargs):
        pass

    def title(self, *args, **kwargs):
        pass

    def caption(self, *args, **kwargs):
        pass

    def info(self, *args, **kwargs):
        pass

    def warning(self, *args, **kwargs):
        pass

    def error(self, *args, **kwargs):
        pass

    def success(self, *args, **kwargs):
        pass

    def text(self, *args, **kwargs):
        pass

    def metric(self, *args, **kwargs):
        pass

    def dataframe(self, *args, **kwargs):
        pass

    def plotly_chart(self, *args, **kwargs):
        pass

    def graphviz_chart(self, *args, **kwargs):
        pass

    def columns(self, spec):
        count = spec if isinstance(spec, int) else len(spec)
        return [DummyColumn() for _ in range(count)]

    def tabs(self, names):
        return [DummyColumn() for _ in names]

    @contextmanager
    def expander(self, *args, **kwargs):
        yield DummyColumn()

    @contextmanager
    def chat_message(self, *args, **kwargs):
        yield DummyColumn()

    @contextmanager
    def spinner(self, *args, **kwargs):
        yield

    def selectbox(self, label, options, index=0, **kwargs):
        return options[index] if options else None

    def slider(self, label, min_value=0, max_value=1, value=0.5, **kwargs):
        return value

    def number_input(self, label, value=1.0, **kwargs):
        return value

    def text_input(self, *args, **kwargs):
        return ""

    def file_uploader(self, *args, **kwargs):
        return None

    def chat_input(self, *args, **kwargs):
        return None

    def button(self, *args, **kwargs):
        return False

    def checkbox(self, label, value=False, **kwargs):
        return value

    def progress(self, value):
        pass

    def empty(self):
        return self

    def download_button(self, *args, **kwargs):
        return False

    def rerun(self):
        pass


def _seed_db(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "ui_test.db"))
    result = ExecutionResult(
        query="Calculate 2 + 2 and explain",
        response="The result is 4.",
        complexity=ComplexityAssessment(
            level=ComplexityLevel.LOW,
            task_type=TaskType.MATH,
            reasoning_steps=1,
            needs_retrieval=False,
            needs_math=True,
            needs_code=False,
            context_sensitivity=0.0,
            reliability_requirement=0.95,
            explanation="Simple math",
        ),
        route_plan=RoutePlan(
            route_type=RouteType.MATH_TOOL,
            primary_model_id="groq-llama-8b",
            tools=["calculator"],
            verification_strategy=VerificationStrategy.TOOL_VERIFY,
            rationale="Math route selected",
        ),
        verification=VerificationResult(
            passed=True,
            confidence=0.95,
            evidence_coverage=1.0,
            model_reported_confidence=None,
            verification_score=0.95,
            quality_assessment="HIGH",
            verification_method="tool_verify",
        ),
        escalation_events=[
            EscalationEvent(
                reason="Initial check failed",
                from_model="groq-llama-8b",
                to_model="gemini-flash",
                attempt=1,
            )
        ],
        trace=[
            TraceEntry(
                timestamp=datetime.now(),
                component="math_tool",
                operation="calculate",
                latency_ms=3.2,
                success=True,
            ),
            TraceEntry(
                timestamp=datetime.now(),
                component="model",
                operation="inference",
                latency_ms=45.0,
                tokens_in=12,
                tokens_out=8,
                estimated_cost_usd=0.0,
                success=True,
            ),
            TraceEntry(
                timestamp=datetime.now(),
                component="model",
                operation="escalated_inference",
                latency_ms=65.0,
                tokens_in=15,
                tokens_out=10,
                estimated_cost_usd=0.0001,
                success=True,
            ),
        ],
        total_latency_ms=115.0,
        total_cost_usd=0.0001,
        total_model_calls=2,
        total_tool_calls=1,
        budget_mode=BudgetMode.BALANCED,
        timestamp=datetime.now(),
        success=True,
    )
    db.save_execution(result)
    return db, result


def test_app_components_initialize_cleanly():
    db = app.initialize_database.__wrapped__()
    registry = ModelRegistry({})
    light = StubModelAdapter("groq-llama-8b", ModelTier.LIGHTWEIGHT, available=True)
    registry.register_model(light.config, light)
    rag = app.initialize_rag.__wrapped__()
    calc, code_exec = app.initialize_tools.__wrapped__()
    engine = app.initialize_engine(registry, db, rag, calc, code_exec)
    assert engine is not None
    db.close()


def test_ui_helpers_and_graph_builder(tmp_path, monkeypatch):
    dummy_st = DummyStreamlit()
    for mod in (components, dashboard, playground, routing_visualizer, model_management, analytics_page, execution_history):
        monkeypatch.setattr(mod, "st", dummy_st)

    assert components.format_latency(0.5) == "<1ms"
    assert components.format_latency(250) == "250ms"
    assert components.format_latency(1500) == "1.50s"
    assert components.format_cost(0.0) == "$0.00"
    assert "$0.000500" == components.format_cost(0.0005)

    components.render_metric_card("Queries", "10", delta="+2")
    components.render_complexity_badge(ComplexityLevel.HIGH)
    components.render_route_badge(RouteType.HYBRID)

    db, sample_result = _seed_db(tmp_path)
    execution_record = db.get_execution_by_id(1)
    nx_graph = routing_visualizer.build_execution_graph(execution_record)
    gv_graph = routing_visualizer.to_graphviz(nx_graph)
    assert nx_graph.number_of_nodes() >= 7
    assert "Escalation #1" in gv_graph.source

    registry = ModelRegistry({})
    light = StubModelAdapter("groq-llama-8b", ModelTier.LIGHTWEIGHT, available=True)
    registry.register_model(light.config, light)
    mock_engine = MagicMock()
    dummy_st.session_state["execution_details"] = [sample_result]

    db.save_benchmark_run(
        dataset_size=2,
        fixed_model="gemini-flash",
        summary={"fixed_avg_latency": 120.0, "neuroroute_avg_latency": 80.0},
        results={
            "fixed_results": [
                {"id": 1, "query": "What is 5+5?", "category": "math_arithmetic", "latency_ms": 120.0, "cost_usd": 0.001, "model_calls": 1, "success": True}
            ],
            "neuroroute_results": [
                {"id": 1, "query": "What is 5+5?", "category": "math_arithmetic", "latency_ms": 80.0, "cost_usd": 0.0, "model_calls": 1, "route_type": "math_tool", "verification_confidence": 0.95, "escalation_count": 0, "success": True}
            ],
        },
    )

    dashboard.render_dashboard(db)
    playground.render_playground(mock_engine, retrieval_engine=None)
    routing_visualizer.render_routing_visualizer(db)
    model_management.render_model_management(registry, retrieval_engine=None)
    analytics_page.render_analytics(db, mock_engine, registry)
    execution_history.render_execution_history(db)

    dummy_st.session_state["history_page"] = 5
    execution_history.render_execution_history(db)
    assert dummy_st.session_state["history_page"] == 0

    db.close()
