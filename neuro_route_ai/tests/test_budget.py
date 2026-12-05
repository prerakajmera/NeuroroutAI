from config import BudgetMode, VerificationStrategy
from core.budget_manager import BudgetManager


def test_budget_modes_enforce_distinct_constraints():
    eco = BudgetManager(BudgetMode.ECONOMY)
    bal = BudgetManager(BudgetMode.BALANCED)
    qual = BudgetManager(BudgetMode.QUALITY)

    assert eco.get_verification_strategy() == VerificationStrategy.NONE
    assert bal.get_verification_strategy() == VerificationStrategy.SELF_CHECK
    assert qual.get_verification_strategy() == VerificationStrategy.CROSS_MODEL

    assert eco.get_top_k() < bal.get_top_k() < qual.get_top_k()
    assert eco.get_constraints().max_cost_usd < bal.get_constraints().max_cost_usd < qual.get_constraints().max_cost_usd
    assert eco.get_constraints().max_retries < bal.get_constraints().max_retries < qual.get_constraints().max_retries
    assert eco.get_constraints().max_escalation_tiers < bal.get_constraints().max_escalation_tiers < qual.get_constraints().max_escalation_tiers


def test_budget_manager_boundary_checks():
    manager = BudgetManager(BudgetMode.ECONOMY)
    assert manager.can_retry(0) is True
    assert manager.can_retry(1) is False
    assert manager.can_escalate(0) is False
    assert manager.is_within_time(14.9) is True
    assert manager.is_within_time(15.1) is False
    assert manager.is_within_cost(0.004) is True
    assert manager.is_within_cost(0.006) is False

    manager.set_mode(BudgetMode.QUALITY)
    assert manager.can_escalate(1) is True
    assert manager.can_escalate(2) is False
