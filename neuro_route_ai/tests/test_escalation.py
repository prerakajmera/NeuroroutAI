from config import ModelTier, VerificationResult
from core.budget_manager import BudgetManager
from core.escalation_engine import EscalationEngine
from config import BudgetMode
from models.registry import ModelRegistry
from tests.conftest import StubModelAdapter


def _build_registry():
    registry = ModelRegistry({})
    for mid, tier in [
        ("groq-llama-8b", ModelTier.LIGHTWEIGHT),
        ("gemini-flash", ModelTier.ADVANCED),
        ("groq-llama-70b", ModelTier.VERIFICATION),
    ]:
        adapter = StubModelAdapter(mid, tier, available=True)
        registry.register_model(adapter.config, adapter)
    return registry


def test_escalation_respects_budget_and_retry_limits():
    registry = _build_registry()
    budget = BudgetManager(BudgetMode.BALANCED)
    escalation = EscalationEngine(registry, budget)

    failed_ver = VerificationResult(passed=False, confidence=0.2, evidence_coverage=0.4)
    passed_ver = VerificationResult(passed=True, confidence=0.9, evidence_coverage=0.9)

    assert escalation.should_escalate(passed_ver, 0, 0.0, 1.0) is False
    assert escalation.should_escalate(failed_ver, 0, 0.0, 1.0) is True
    assert escalation.should_escalate(failed_ver, 2, 0.0, 1.0) is False
    assert escalation.should_escalate(failed_ver, 0, 0.05, 1.0) is False
    assert escalation.should_escalate(failed_ver, 0, 0.0, 40.0) is False


def test_escalation_target_progression_and_ceiling():
    registry = _build_registry()
    budget = BudgetManager(BudgetMode.QUALITY)
    escalation = EscalationEngine(registry, budget)

    target1 = escalation.get_escalation_target("groq-llama-8b", 0, max_escalation_tier=ModelTier.VERIFICATION)
    assert target1 == "gemini-flash"

    target2 = escalation.get_escalation_target("gemini-flash", 1, max_escalation_tier=ModelTier.VERIFICATION)
    assert target2 == "groq-llama-70b"

    target3 = escalation.get_escalation_target("groq-llama-70b", 2, max_escalation_tier=ModelTier.VERIFICATION)
    assert target3 is None

    blocked = escalation.get_escalation_target("groq-llama-8b", 0, max_escalation_tier=ModelTier.LIGHTWEIGHT)
    assert blocked is None


def test_escalation_loop_prevention():
    registry = _build_registry()
    budget = BudgetManager(BudgetMode.QUALITY)
    escalation = EscalationEngine(registry, budget)

    assert escalation.is_response_loop("groq-llama-8b", "same failing output") is False
    assert escalation.is_response_loop("groq-llama-8b", "same failing output") is True
    escalation.reset()
    assert escalation.is_response_loop("groq-llama-8b", "same failing output") is False
