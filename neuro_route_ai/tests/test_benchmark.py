import json
from pathlib import Path

from config import BudgetMode, ModelResponse, ModelTier
from benchmark.evaluator import BenchmarkEvaluator
from benchmark.fixed_pipeline import FixedPipeline
from benchmark.runner import BenchmarkRunner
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
from tests.conftest import StubModelAdapter


def test_benchmark_dataset_has_at_least_50_diverse_queries():
    dataset_path = Path(__file__).resolve().parent.parent / "benchmark" / "test_dataset.json"
    with open(dataset_path, "r", encoding="utf-8") as f:
        dataset = json.load(f)

    assert len(dataset) >= 50
    categories = {item["category"] for item in dataset}
    assert {"simple_factual", "math_arithmetic", "math_symbolic", "coding", "reasoning", "analytical", "document"}.issubset(categories)


def test_benchmark_runner_and_evaluator_end_to_end(tmp_path):
    registry = ModelRegistry({})
    light = StubModelAdapter("groq-llama-8b", ModelTier.LIGHTWEIGHT, available=True)
    adv = StubModelAdapter("gemini-flash", ModelTier.ADVANCED, available=True, cost_in=0.001, cost_out=0.002)
    ver = StubModelAdapter(
        "groq-llama-70b",
        ModelTier.VERIFICATION,
        available=True,
        responses=[
            ModelResponse(
                text='{"addresses_question": true, "factual_errors": [], "missing_info": false, "confidence": 8, "verification_score": 8, "issues": [], "recommendation": "ACCEPT"}',
                model_id="groq-llama-70b",
                tokens_in=20,
                tokens_out=20,
                success=True,
            )
            for _ in range(10)
        ],
    )
    registry.register_model(light.config, light)
    registry.register_model(adv.config, adv)
    registry.register_model(ver.config, ver)

    db = DatabaseManager(db_path=str(tmp_path / "bench.db"))
    budget = BudgetManager(BudgetMode.BALANCED)
    calc = Calculator()
    engine = ExecutionEngine(
        model_registry=registry,
        budget_manager=budget,
        db_manager=db,
        preprocessor=InputPreprocessor(),
        complexity_analyzer=ComplexityAnalyzer(),
        routing_engine=RoutingEngine(registry, budget),
        verification_engine=VerificationEngine(registry, calc),
        escalation_engine=EscalationEngine(registry, budget),
        calculator=calc,
        code_executor=CodeExecutor(),
    )

    fixed = FixedPipeline(adv)
    runner = BenchmarkRunner(engine, fixed, judge_adapter=ver)
    progress_calls = []
    results = runner.run_partial(
        0,
        5,
        delay_seconds=0.0,
        progress_callback=lambda c, t, item: progress_calls.append((c, t)),
        score_quality=True,
    )

    assert results["dataset_size"] == 5
    assert len(results["fixed_results"]) == 5
    assert len(results["neuroroute_results"]) == 5
    assert len(progress_calls) == 5

    evaluator = BenchmarkEvaluator(results)
    metrics = evaluator.compute_metrics()
    table = evaluator.generate_summary_table()
    charts = evaluator.generate_comparison_charts()

    assert metrics["fixed_total_model_calls"] == 5
    assert metrics["neuroroute_routing_accuracy"] == 1.0
    assert "Routing Accuracy" in table["Metric"].values
    assert "Answer Quality (1-5)" in table["Metric"].values
    assert "NeuroRoute" in table.columns
    assert "latency_comparison" in charts
    assert "Methodology" in evaluator.get_limitations_text()
    db.close()
