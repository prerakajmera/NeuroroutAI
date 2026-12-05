from config import BudgetMode, BudgetConstraints, VerificationStrategy, BUDGET_CONSTRAINTS


class BudgetManager:
    def __init__(self, mode: BudgetMode = BudgetMode.BALANCED):
        self._mode = mode
        self._constraints = BUDGET_CONSTRAINTS[mode]

    def get_constraints(self) -> BudgetConstraints:
        return self._constraints

    def set_mode(self, mode: BudgetMode):
        self._mode = mode
        self._constraints = BUDGET_CONSTRAINTS[mode]

    @property
    def mode(self) -> BudgetMode:
        return self._mode

    def can_retry(self, current_retries: int) -> bool:
        return current_retries < self._constraints.max_retries

    def can_escalate(self, current_tier_index: int) -> bool:
        return current_tier_index < self._constraints.max_escalation_tiers

    def is_within_time(self, elapsed_seconds: float) -> bool:
        return elapsed_seconds < self._constraints.max_time_seconds

    def is_within_cost(self, current_cost: float) -> bool:
        return current_cost < self._constraints.max_cost_usd

    def get_verification_strategy(self) -> VerificationStrategy:
        return self._constraints.verification_strategy

    def get_top_k(self) -> int:
        return self._constraints.top_k_retrieval
