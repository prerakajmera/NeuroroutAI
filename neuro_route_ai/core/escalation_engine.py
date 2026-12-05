import hashlib
from typing import Optional

from config import (
    VerificationResult,
    EscalationEvent,
    ModelTier,
)
from models.registry import ModelRegistry
from core.budget_manager import BudgetManager


TIER_ORDER = [ModelTier.LIGHTWEIGHT, ModelTier.ADVANCED, ModelTier.VERIFICATION]


class EscalationEngine:
    def __init__(self, model_registry: ModelRegistry, budget_manager: BudgetManager):
        self._registry = model_registry
        self._budget_manager = budget_manager
        self._seen_responses = set()

    def reset(self):
        self._seen_responses = set()

    def should_escalate(
        self,
        verification: VerificationResult,
        current_retries: int,
        current_cost: float,
        elapsed_time: float,
    ) -> bool:
        if verification.passed:
            return False

        if not self._budget_manager.can_retry(current_retries):
            return False

        if not self._budget_manager.can_escalate(current_retries):
            return False

        if not self._budget_manager.is_within_cost(current_cost):
            return False

        if not self._budget_manager.is_within_time(elapsed_time):
            return False

        return True

    def is_response_loop(self, model_id: str, response_text: str) -> bool:
        response_hash = hashlib.md5(f"{model_id}:{response_text[:200]}".encode()).hexdigest()
        if response_hash in self._seen_responses:
            return True
        self._seen_responses.add(response_hash)
        return False

    def get_escalation_target(
        self,
        current_model_id: str,
        attempt: int,
        max_escalation_tier: Optional[ModelTier] = None,
    ) -> Optional[str]:
        if not self._budget_manager.can_escalate(attempt):
            return None

        current_config = self._registry.get_all_configs().get(current_model_id)
        if not current_config:
            return None

        current_tier = current_config.tier
        try:
            current_index = TIER_ORDER.index(current_tier)
        except ValueError:
            current_index = 0

        max_index = len(TIER_ORDER) - 1
        if max_escalation_tier is not None and max_escalation_tier in TIER_ORDER:
            max_index = TIER_ORDER.index(max_escalation_tier)

        for next_tier in TIER_ORDER[current_index + 1:max_index + 1]:
            adapter = self._registry.get_best_model_for_tier(next_tier)
            if adapter and adapter.config.model_id != current_model_id:
                return adapter.config.model_id

        for peer_adapter in self._registry.get_models_by_tier(current_tier):
            if peer_adapter.config.is_available and peer_adapter.config.model_id != current_model_id:
                return peer_adapter.config.model_id

        return None

    def create_escalation_event(
        self,
        reason: str,
        from_model: str,
        to_model: str,
        attempt: int,
    ) -> EscalationEvent:
        return EscalationEvent(
            reason=reason,
            from_model=from_model,
            to_model=to_model,
            attempt=attempt,
        )
