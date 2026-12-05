from config import (
    BudgetMode,
    ComplexityAssessment,
    ComplexityLevel,
    ModelTier,
    RouteType,
    TaskType,
    VerificationStrategy,
)
from core.budget_manager import BudgetManager
from core.routing_engine import RoutingEngine
from models.registry import ModelRegistry
from tests.conftest import StubModelAdapter


def _build_registry():
    registry = ModelRegistry({})
    registry.register_model(
        StubModelAdapter("groq-llama-8b", ModelTier.LIGHTWEIGHT, available=True).config,
        StubModelAdapter("groq-llama-8b", ModelTier.LIGHTWEIGHT, available=True),
    )
    registry.register_model(
        StubModelAdapter("gemini-flash", ModelTier.ADVANCED, available=True).config,
        StubModelAdapter("gemini-flash", ModelTier.ADVANCED, available=True),
    )
    registry.register_model(
        StubModelAdapter("groq-llama-70b", ModelTier.VERIFICATION, available=True).config,
        StubModelAdapter("groq-llama-70b", ModelTier.VERIFICATION, available=True),
    )
    return registry


def test_dynamic_routing_across_task_types():
    registry = _build_registry()
    budget = BudgetManager(BudgetMode.BALANCED)
    router = RoutingEngine(registry, budget)

    low_plan = router.plan(
        ComplexityAssessment(
            level=ComplexityLevel.LOW,
            task_type=TaskType.FACTUAL,
            reasoning_steps=1,
            needs_retrieval=False,
            needs_math=False,
            needs_code=False,
            context_sensitivity=0.1,
            reliability_requirement=0.4,
        )
    )
    assert low_plan.route_type == RouteType.LIGHTWEIGHT
    assert low_plan.primary_model_id == "groq-llama-8b"

    high_plan = router.plan(
        ComplexityAssessment(
            level=ComplexityLevel.HIGH,
            task_type=TaskType.REASONING,
            reasoning_steps=6,
            needs_retrieval=False,
            needs_math=False,
            needs_code=False,
            context_sensitivity=0.5,
            reliability_requirement=0.8,
        )
    )
    assert high_plan.route_type == RouteType.ADVANCED
    assert high_plan.primary_model_id == "gemini-flash"
    assert high_plan.verification_strategy == VerificationStrategy.CROSS_MODEL

    math_plan = router.plan(
        ComplexityAssessment(
            level=ComplexityLevel.LOW,
            task_type=TaskType.MATH,
            reasoning_steps=1,
            needs_retrieval=False,
            needs_math=True,
            needs_code=False,
            context_sensitivity=0.0,
            reliability_requirement=0.95,
        )
    )
    assert math_plan.route_type == RouteType.MATH_TOOL
    assert "calculator" in math_plan.tools
    assert math_plan.verification_strategy == VerificationStrategy.TOOL_VERIFY

    code_plan = router.plan(
        ComplexityAssessment(
            level=ComplexityLevel.MEDIUM,
            task_type=TaskType.CODE,
            reasoning_steps=3,
            needs_retrieval=False,
            needs_math=False,
            needs_code=True,
            context_sensitivity=0.2,
            reliability_requirement=0.75,
        )
    )
    assert code_plan.route_type == RouteType.CODE_TOOL
    assert "code_executor" in code_plan.tools

    rag_plan = router.plan(
        ComplexityAssessment(
            level=ComplexityLevel.MEDIUM,
            task_type=TaskType.DOCUMENT,
            reasoning_steps=3,
            needs_retrieval=True,
            needs_math=False,
            needs_code=False,
            context_sensitivity=0.85,
            reliability_requirement=0.8,
        ),
        has_documents=True,
    )
    assert rag_plan.route_type == RouteType.RAG
    assert rag_plan.use_rag is True

    hybrid_plan = router.plan(
        ComplexityAssessment(
            level=ComplexityLevel.HIGH,
            task_type=TaskType.DOCUMENT,
            reasoning_steps=5,
            needs_retrieval=True,
            needs_math=True,
            needs_code=False,
            context_sensitivity=0.8,
            reliability_requirement=0.9,
        ),
        has_documents=True,
    )
    assert hybrid_plan.route_type == RouteType.HYBRID
    assert hybrid_plan.use_rag is True
    assert "calculator" in hybrid_plan.tools


def test_budget_modes_change_routing_decisions():
    registry = _build_registry()
    medium_reasoning = ComplexityAssessment(
        level=ComplexityLevel.MEDIUM,
        task_type=TaskType.REASONING,
        reasoning_steps=3,
        needs_retrieval=False,
        needs_math=False,
        needs_code=False,
        context_sensitivity=0.4,
        reliability_requirement=0.6,
    )

    economy_router = RoutingEngine(registry, BudgetManager(BudgetMode.ECONOMY))
    balanced_router = RoutingEngine(registry, BudgetManager(BudgetMode.BALANCED))
    quality_router = RoutingEngine(registry, BudgetManager(BudgetMode.QUALITY))

    eco_plan = economy_router.plan(medium_reasoning)
    bal_plan = balanced_router.plan(medium_reasoning)
    qual_plan = quality_router.plan(medium_reasoning)

    assert eco_plan.primary_model_id == "groq-llama-8b"
    assert eco_plan.verification_strategy == VerificationStrategy.NONE

    assert bal_plan.primary_model_id == "gemini-flash"
    assert bal_plan.verification_strategy == VerificationStrategy.SELF_CHECK

    assert qual_plan.primary_model_id == "gemini-flash"
    assert qual_plan.verification_strategy == VerificationStrategy.CROSS_MODEL
    assert qual_plan.max_escalation_tier == ModelTier.VERIFICATION


def test_model_fallback_when_preferred_tier_unavailable():
    registry = ModelRegistry({})
    only_light = StubModelAdapter("groq-llama-8b", ModelTier.LIGHTWEIGHT, available=True)
    unavailable_adv = StubModelAdapter("gemini-flash", ModelTier.ADVANCED, available=False)
    registry.register_model(only_light.config, only_light)
    registry.register_model(unavailable_adv.config, unavailable_adv)

    router = RoutingEngine(registry, BudgetManager(BudgetMode.BALANCED))
    plan = router.plan(
        ComplexityAssessment(
            level=ComplexityLevel.HIGH,
            task_type=TaskType.REASONING,
            reasoning_steps=6,
            needs_retrieval=False,
            needs_math=False,
            needs_code=False,
            context_sensitivity=0.5,
            reliability_requirement=0.8,
        )
    )
    assert plan.primary_model_id == "groq-llama-8b"
