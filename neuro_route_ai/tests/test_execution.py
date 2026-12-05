from config import BudgetMode, ModelResponse, ModelTier, RouteType
from core.budget_manager import BudgetManager
from core.complexity_analyzer import ComplexityAnalyzer
from core.escalation_engine import EscalationEngine
from core.execution_engine import ExecutionEngine
from core.preprocessor import InputPreprocessor
from core.routing_engine import RoutingEngine
from core.verification_engine import VerificationEngine
from models.registry import ModelRegistry
from tools.calculator import Calculator
from tools.code_executor import CodeExecutor
from tracking.db_manager import DatabaseManager
from ui.routing_visualizer import build_execution_graph, to_graphviz
from tests.conftest import StubModelAdapter


def _build_engine(tmp_path, light_responses=None, adv_responses=None, ver_responses=None):
    registry = ModelRegistry({})
    light = StubModelAdapter("groq-llama-8b", ModelTier.LIGHTWEIGHT, provider="groq", available=True, responses=light_responses)
    adv = StubModelAdapter("gemini-flash", ModelTier.ADVANCED, provider="gemini", available=True, responses=adv_responses, cost_in=0.001, cost_out=0.002)
    ver = StubModelAdapter("groq-llama-70b", ModelTier.VERIFICATION, provider="groq", available=True, responses=ver_responses)

    registry.register_model(light.config, light)
    registry.register_model(adv.config, adv)
    registry.register_model(ver.config, ver)

    db = DatabaseManager(db_path=str(tmp_path / "exec.db"))
    budget = BudgetManager(BudgetMode.BALANCED)
    calc = Calculator()
    code_exec = CodeExecutor()
    analyzer = ComplexityAnalyzer()
    router = RoutingEngine(registry, budget)
    verifier = VerificationEngine(registry, calc)
    escalator = EscalationEngine(registry, budget)

    engine = ExecutionEngine(
        model_registry=registry,
        budget_manager=budget,
        db_manager=db,
        preprocessor=InputPreprocessor(),
        complexity_analyzer=analyzer,
        routing_engine=router,
        verification_engine=verifier,
        escalation_engine=escalator,
        calculator=calc,
        code_executor=code_exec,
    )
    return engine, db, light, adv, ver


def test_empty_query_rejected_cleanly(tmp_path):
    engine, db, _, _, _ = _build_engine(tmp_path)
    result = engine.execute("   ")
    assert result.success is False
    assert result.error == "Empty query"
    db.close()


def test_simple_query_executes_lightweight_route(tmp_path):
    engine, db, light, adv, _ = _build_engine(
        tmp_path,
        light_responses=[
            ModelResponse(text="Paris is the capital of France.", model_id="groq-llama-8b", tokens_in=10, tokens_out=8, success=True)
        ],
    )
    result = engine.execute("What is the capital of France?", budget_mode=BudgetMode.ECONOMY)
    assert result.success is True
    assert result.route_plan.route_type == RouteType.LIGHTWEIGHT
    assert result.route_plan.primary_model_id == "groq-llama-8b"
    assert len(light.calls) == 1
    assert len(adv.calls) == 0
    assert result.total_model_calls == 1
    db.close()


def test_math_verification_failure_triggers_real_escalation(tmp_path):
    engine, db, light, adv, _ = _build_engine(
        tmp_path,
        light_responses=[
            ModelResponse(text="The answer is 12.", model_id="groq-llama-8b", tokens_in=20, tokens_out=5, success=True)
        ],
        adv_responses=[
            ModelResponse(text="The exact answer is 20501.", model_id="gemini-flash", tokens_in=30, tokens_out=10, success=True)
        ],
    )

    result = engine.execute("What is 247 times 83?", budget_mode=BudgetMode.BALANCED)
    assert result.success is True
    assert len(result.escalation_events) == 1
    assert result.escalation_events[0].from_model == "groq-llama-8b"
    assert result.escalation_events[0].to_model == "gemini-flash"
    assert result.verification.passed is True
    assert "20501" in result.response

    saved = db.get_execution_by_id(1)
    nx_graph = build_execution_graph(saved)
    gv_graph = to_graphviz(nx_graph)
    assert nx_graph.number_of_nodes() >= 5
    assert "Escalation #1" in gv_graph.source
    db.close()


def test_code_route_executes_generated_python_safely(tmp_path):
    engine, db, _, adv, ver = _build_engine(
        tmp_path,
        adv_responses=[
            ModelResponse(
                text="```python\ndef add(a, b):\n    return a + b\nprint(add(3, 4))\n```",
                model_id="gemini-flash",
                tokens_in=25,
                tokens_out=30,
                success=True,
            )
        ],
        ver_responses=[
            ModelResponse(
                text='{"addresses_question": true, "factual_errors": [], "missing_info": false, "confidence": 9, "verification_score": 9, "issues": [], "recommendation": "ACCEPT"}',
                model_id="groq-llama-70b",
                tokens_in=40,
                tokens_out=20,
                success=True,
            )
        ],
    )

    result = engine.execute("Write a Python function to add two numbers", budget_mode=BudgetMode.QUALITY)
    assert result.success is True
    assert result.route_plan.route_type == RouteType.CODE_TOOL
    assert result.total_tool_calls >= 1
    assert any(t.component == "code_tool" and t.success for t in result.trace)
    assert result.verification.passed is True
    assert result.verification.verification_score == 0.9
    db.close()


def test_document_query_without_uploaded_pdf_reports_warning(tmp_path):
    engine, db, _, adv, _ = _build_engine(
        tmp_path,
        adv_responses=[
            ModelResponse(text="No PDF uploaded.", model_id="gemini-flash", tokens_in=20, tokens_out=10, success=True)
        ],
    )
    result = engine.execute("Summarize the uploaded PDF document.", budget_mode=BudgetMode.ECONOMY)
    assert result.success is True
    assert "no pdf documents" in result.response.lower()
    assert any(t.component == "rag" and not t.success for t in result.trace)
    db.close()


def test_provider_failover_recovers_on_primary_failure(tmp_path):
    engine, db, light, adv, _ = _build_engine(
        tmp_path,
        light_responses=[
            ModelResponse(text="", model_id="groq-llama-8b", success=False, error="Timeout after 60s")
        ],
        adv_responses=[
            ModelResponse(text="Tokyo is the capital of Japan.", model_id="gemini-flash", tokens_in=12, tokens_out=8, success=True)
        ],
    )
    result = engine.execute("What is the capital of Japan?", budget_mode=BudgetMode.ECONOMY)
    assert result.success is True
    assert "Tokyo" in result.response
    assert result.route_plan.primary_model_id == "gemini-flash"
    assert len(result.escalation_events) == 1
    assert "failover" in result.escalation_events[0].reason.lower()
    db.close()


def test_api_failure_returns_unsuccessful_execution_not_fake_answer(tmp_path):
    engine, db, light, adv, ver = _build_engine(
        tmp_path,
        light_responses=[
            ModelResponse(text="", model_id="groq-llama-8b", success=False, error="Timeout after 60s")
        ],
        adv_responses=[
            ModelResponse(text="", model_id="gemini-flash", success=False, error="503 Unavailable")
        ],
        ver_responses=[
            ModelResponse(text="", model_id="groq-llama-70b", success=False, error="503 Unavailable")
        ],
    )
    result = engine.execute("What is the capital of Japan?", budget_mode=BudgetMode.ECONOMY)
    assert result.success is False
    assert "503 Unavailable" in result.error or "Timeout" in result.error
    db.close()
