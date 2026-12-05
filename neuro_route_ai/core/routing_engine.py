from config import (
    ComplexityAssessment,
    ComplexityLevel,
    RoutePlan,
    RouteType,
    VerificationStrategy,
    ModelTier,
    BudgetMode,
)
from models.registry import ModelRegistry
from core.budget_manager import BudgetManager


class RoutingEngine:
    def __init__(self, model_registry: ModelRegistry, budget_manager: BudgetManager):
        self._registry = model_registry
        self._budget_manager = budget_manager

    def plan(self, assessment: ComplexityAssessment, has_documents: bool = False) -> RoutePlan:
        mode = self._budget_manager.mode
        constraints = self._budget_manager.get_constraints()

        tools = []
        use_rag = False

        if assessment.needs_math:
            tools.append("calculator")
        if assessment.needs_code:
            tools.append("code_executor")
        if assessment.needs_retrieval and has_documents:
            use_rag = True

        model_tier = self._select_tier(assessment.level, mode)
        primary_model_id = self._select_model(model_tier)

        verification = self._select_verification(assessment, mode, constraints)
        max_escalation = self._select_escalation_ceiling(assessment.level, mode)
        route_type = self._determine_route_type(assessment, mode, tools, use_rag)
        cost_budget = constraints.max_cost_usd
        rationale = self._build_rationale(
            assessment, mode, route_type, primary_model_id, tools, use_rag, has_documents, verification
        )

        return RoutePlan(
            route_type=route_type,
            primary_model_id=primary_model_id,
            tools=tools,
            use_rag=use_rag,
            verification_strategy=verification,
            max_escalation_tier=max_escalation,
            cost_budget=cost_budget,
            rationale=rationale,
        )

    def _select_tier(self, level: ComplexityLevel, mode: BudgetMode) -> ModelTier:
        tier_matrix = {
            (ComplexityLevel.LOW, BudgetMode.ECONOMY): ModelTier.LIGHTWEIGHT,
            (ComplexityLevel.LOW, BudgetMode.BALANCED): ModelTier.LIGHTWEIGHT,
            (ComplexityLevel.LOW, BudgetMode.QUALITY): ModelTier.LIGHTWEIGHT,
            (ComplexityLevel.MEDIUM, BudgetMode.ECONOMY): ModelTier.LIGHTWEIGHT,
            (ComplexityLevel.MEDIUM, BudgetMode.BALANCED): ModelTier.ADVANCED,
            (ComplexityLevel.MEDIUM, BudgetMode.QUALITY): ModelTier.ADVANCED,
            (ComplexityLevel.HIGH, BudgetMode.ECONOMY): ModelTier.LIGHTWEIGHT,
            (ComplexityLevel.HIGH, BudgetMode.BALANCED): ModelTier.ADVANCED,
            (ComplexityLevel.HIGH, BudgetMode.QUALITY): ModelTier.ADVANCED,
            (ComplexityLevel.CRITICAL, BudgetMode.ECONOMY): ModelTier.ADVANCED,
            (ComplexityLevel.CRITICAL, BudgetMode.BALANCED): ModelTier.ADVANCED,
            (ComplexityLevel.CRITICAL, BudgetMode.QUALITY): ModelTier.VERIFICATION,
        }
        return tier_matrix.get((level, mode), ModelTier.ADVANCED)

    def _select_verification(self, assessment: ComplexityAssessment, mode: BudgetMode, constraints) -> VerificationStrategy:
        if assessment.needs_math:
            return VerificationStrategy.TOOL_VERIFY

        verification_matrix = {
            (ComplexityLevel.LOW, BudgetMode.ECONOMY): VerificationStrategy.NONE,
            (ComplexityLevel.LOW, BudgetMode.BALANCED): VerificationStrategy.NONE,
            (ComplexityLevel.LOW, BudgetMode.QUALITY): VerificationStrategy.SELF_CHECK,
            (ComplexityLevel.MEDIUM, BudgetMode.ECONOMY): VerificationStrategy.NONE,
            (ComplexityLevel.MEDIUM, BudgetMode.BALANCED): VerificationStrategy.SELF_CHECK,
            (ComplexityLevel.MEDIUM, BudgetMode.QUALITY): VerificationStrategy.CROSS_MODEL,
            (ComplexityLevel.HIGH, BudgetMode.ECONOMY): VerificationStrategy.SELF_CHECK,
            (ComplexityLevel.HIGH, BudgetMode.BALANCED): VerificationStrategy.CROSS_MODEL,
            (ComplexityLevel.HIGH, BudgetMode.QUALITY): VerificationStrategy.CROSS_MODEL,
            (ComplexityLevel.CRITICAL, BudgetMode.ECONOMY): VerificationStrategy.SELF_CHECK,
            (ComplexityLevel.CRITICAL, BudgetMode.BALANCED): VerificationStrategy.CROSS_MODEL,
            (ComplexityLevel.CRITICAL, BudgetMode.QUALITY): VerificationStrategy.CROSS_MODEL,
        }
        return verification_matrix.get((assessment.level, mode), constraints.verification_strategy)

    def _select_escalation_ceiling(self, level: ComplexityLevel, mode: BudgetMode) -> ModelTier:
        if mode == BudgetMode.ECONOMY:
            return ModelTier.LIGHTWEIGHT
        if level in (ComplexityLevel.HIGH, ComplexityLevel.CRITICAL) or mode == BudgetMode.QUALITY:
            return ModelTier.VERIFICATION
        return ModelTier.ADVANCED

    def _select_model(self, tier: ModelTier) -> str:
        adapter = self._registry.get_best_model_for_tier(tier)
        if adapter:
            return adapter.config.model_id

        fallback_order = {
            ModelTier.LIGHTWEIGHT: [ModelTier.ADVANCED, ModelTier.VERIFICATION],
            ModelTier.ADVANCED: [ModelTier.VERIFICATION, ModelTier.LIGHTWEIGHT],
            ModelTier.VERIFICATION: [ModelTier.ADVANCED, ModelTier.LIGHTWEIGHT],
        }
        for fallback_tier in fallback_order.get(tier, []):
            adapter = self._registry.get_best_model_for_tier(fallback_tier)
            if adapter:
                return adapter.config.model_id

        tier_matches = self._registry.get_models_by_tier(tier)
        if tier_matches:
            return tier_matches[0].config.model_id

        all_configs = list(self._registry.get_all_configs().keys())
        return all_configs[0] if all_configs else "groq-llama-8b"

    def _determine_route_type(
        self, assessment: ComplexityAssessment, mode: BudgetMode, tools: list, use_rag: bool
    ) -> RouteType:
        has_tools = len(tools) > 0

        if use_rag and has_tools:
            return RouteType.HYBRID
        if use_rag:
            return RouteType.RAG
        if "calculator" in tools and "code_executor" in tools:
            return RouteType.HYBRID
        if "calculator" in tools:
            return RouteType.MATH_TOOL
        if "code_executor" in tools:
            return RouteType.CODE_TOOL

        if mode == BudgetMode.QUALITY and assessment.level in (ComplexityLevel.HIGH, ComplexityLevel.CRITICAL):
            return RouteType.MULTI_MODEL
        if assessment.level == ComplexityLevel.CRITICAL:
            return RouteType.MULTI_MODEL
        if assessment.level == ComplexityLevel.LOW:
            return RouteType.LIGHTWEIGHT
        if assessment.level == ComplexityLevel.MEDIUM and mode == BudgetMode.ECONOMY:
            return RouteType.LIGHTWEIGHT
        if assessment.level == ComplexityLevel.HIGH and mode == BudgetMode.ECONOMY:
            return RouteType.LIGHTWEIGHT
        return RouteType.ADVANCED

    def _build_rationale(
        self, assessment, mode, route_type, model_id, tools, use_rag, has_documents, verification
    ) -> str:
        parts = [
            f"Complexity: {assessment.level.value}",
            f"Task: {assessment.task_type.value}",
            f"Budget: {mode.value}",
            f"Route: {route_type.value}",
            f"Model: {model_id}",
        ]
        if tools:
            parts.append(f"Tools: {', '.join(tools)}")
        if use_rag:
            parts.append("RAG: enabled")
        elif assessment.needs_retrieval and not has_documents:
            parts.append("RAG: requested (no documents uploaded)")
        parts.append(f"Verification: {verification.value}")
        parts.append(f"Reason: {assessment.explanation}")
        return " | ".join(parts)
