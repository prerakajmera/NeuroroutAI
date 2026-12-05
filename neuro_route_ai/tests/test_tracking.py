from datetime import datetime

from config import (
    BudgetMode,
    ComplexityAssessment,
    ComplexityLevel,
    EscalationEvent,
    ExecutionResult,
    RoutePlan,
    RouteType,
    TaskType,
    TraceEntry,
    VerificationResult,
    VerificationStrategy,
)
from tracking.db_manager import DatabaseManager
from tracking.cost_tracker import CostTracker


def test_database_persistence_and_analytics_aggregation(tmp_path):
    db_file = tmp_path / "test_neuroroute.db"
    db = DatabaseManager(db_path=str(db_file))

    result = ExecutionResult(
        query="What is 247 times 83?",
        response="20501",
        complexity=ComplexityAssessment(
            level=ComplexityLevel.LOW,
            task_type=TaskType.MATH,
            reasoning_steps=1,
            needs_retrieval=False,
            needs_math=True,
            needs_code=False,
            context_sensitivity=0.0,
            reliability_requirement=0.95,
            explanation="Arithmetic calculation",
        ),
        route_plan=RoutePlan(
            route_type=RouteType.MATH_TOOL,
            primary_model_id="groq-llama-8b",
            tools=["calculator"],
            verification_strategy=VerificationStrategy.TOOL_VERIFY,
            rationale="Math route",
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
                reason="Initial attempt mismatch",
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
                latency_ms=4.5,
                success=True,
            ),
            TraceEntry(
                timestamp=datetime.now(),
                component="model",
                operation="inference",
                latency_ms=120.0,
                tokens_in=25,
                tokens_out=15,
                estimated_cost_usd=0.0001,
                success=True,
            ),
        ],
        total_latency_ms=130.0,
        total_cost_usd=0.0001,
        total_model_calls=1,
        total_tool_calls=1,
        budget_mode=BudgetMode.BALANCED,
        cost_source="estimated",
        total_tokens_in=25,
        total_tokens_out=15,
    )

    execution_id = db.save_execution(result)
    assert execution_id > 0

    fetched = db.get_execution_by_id(execution_id)
    assert fetched["query"] == "What is 247 times 83?"
    assert fetched["route_type"] == "math_tool"
    assert fetched["quality_assessment"] == "HIGH"
    assert len(fetched["trace"]) == 2
    assert len(fetched["escalations"]) == 1

    summary = db.get_analytics_summary()
    assert summary["total_queries"] == 1
    assert summary["escalation_count"] == 1
    assert summary["verification_pass_rate"] == 1.0
    assert summary["route_distribution"]["math_tool"] == 1

    run_id = db.save_benchmark_run(
        dataset_size=2,
        fixed_model="gemini-flash",
        summary={"fixed_avg_latency": 200.0, "neuroroute_avg_latency": 120.0},
        results={"fixed_results": [], "neuroroute_results": []},
    )
    assert run_id > 0
    runs = db.get_benchmark_runs()
    assert len(runs) == 1
    assert runs[0]["fixed_model"] == "gemini-flash"

    db.close()


def test_cost_tracker_calculations():
    tracker = CostTracker()
    assert tracker.estimate_cost("groq-llama-8b", 1000, 1000) == 0.0
    paid_cost = tracker.estimate_cost("openai-gpt4o-mini", 1000, 1000)
    assert abs(paid_cost - 0.00075) < 1e-9
    assert tracker.format_cost(0.0) == "$0.00"


def test_unverified_executions_do_not_skew_verified_metrics(tmp_path):
    db = DatabaseManager(db_path=str(tmp_path / "metrics_test.db"))
    unverified_exec = ExecutionResult(
        query="Hello",
        response="Hi!",
        complexity=ComplexityAssessment(
            level=ComplexityLevel.LOW,
            task_type=TaskType.FACTUAL,
            reasoning_steps=1,
            needs_retrieval=False,
            needs_math=False,
            needs_code=False,
            context_sensitivity=0.0,
            reliability_requirement=0.2,
        ),
        route_plan=RoutePlan(
            route_type=RouteType.LIGHTWEIGHT,
            primary_model_id="groq-llama-8b",
            verification_strategy=VerificationStrategy.NONE,
        ),
        verification=VerificationResult(
            passed=True,
            confidence=0.0,
            evidence_coverage=0.5,
            verification_score=0.0,
            quality_assessment="UNVERIFIED",
            verification_method="none",
        ),
        budget_mode=BudgetMode.ECONOMY,
    )
    verified_exec = ExecutionResult(
        query="2 + 2",
        response="4",
        complexity=ComplexityAssessment(
            level=ComplexityLevel.LOW,
            task_type=TaskType.MATH,
            reasoning_steps=1,
            needs_retrieval=False,
            needs_math=True,
            needs_code=False,
            context_sensitivity=0.0,
            reliability_requirement=0.95,
        ),
        route_plan=RoutePlan(
            route_type=RouteType.MATH_TOOL,
            primary_model_id="groq-llama-8b",
            tools=["calculator"],
            verification_strategy=VerificationStrategy.TOOL_VERIFY,
        ),
        verification=VerificationResult(
            passed=True,
            confidence=0.95,
            evidence_coverage=1.0,
            verification_score=0.95,
            quality_assessment="HIGH",
            verification_method="tool_verify",
        ),
        budget_mode=BudgetMode.BALANCED,
    )
    uid = db.save_execution(unverified_exec)
    db.save_execution(verified_exec)

    fetched = db.get_execution_by_id(uid)
    assert fetched["verification_passed"] is None
    assert fetched["quality_assessment"] == "UNVERIFIED"

    summary = db.get_analytics_summary()
    assert summary["total_queries"] == 2
    assert abs(summary["avg_verification_confidence"] - 0.95) < 1e-9
    assert summary["verification_pass_rate"] == 1.0
    db.close()
