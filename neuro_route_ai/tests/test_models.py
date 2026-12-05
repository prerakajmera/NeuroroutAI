from config import (
    MODEL_CONFIGS,
    ModelConfig,
    ModelTier,
    _safe_budget_mode,
    _safe_int,
    _safe_float,
    BudgetMode,
)
from models.groq_adapter import GroqAdapter
from models.gemini_adapter import GeminiAdapter
from models.openai_adapter import OpenAIAdapter
from models.registry import ModelRegistry


def test_adapters_fail_gracefully_when_keys_missing(monkeypatch):
    monkeypatch.setattr("models.groq_adapter.GROQ_API_KEY", "")
    monkeypatch.setattr("models.gemini_adapter.GEMINI_API_KEY", "")
    monkeypatch.setattr("models.openai_adapter.OPENAI_API_KEY", "")

    groq = GroqAdapter(MODEL_CONFIGS["groq-llama-8b"])
    gemini = GeminiAdapter(MODEL_CONFIGS["gemini-flash"])
    openai = OpenAIAdapter(MODEL_CONFIGS["openai-gpt4o-mini"])

    assert groq.health_check() is False
    assert gemini.health_check() is False
    assert openai.health_check() is False

    groq_resp = groq.generate("hello")
    gemini_resp = gemini.generate("hello")
    openai_resp = openai.generate("hello")

    assert groq_resp.success is False
    assert "not configured" in groq_resp.error.lower()
    assert gemini_resp.success is False
    assert "not configured" in gemini_resp.error.lower()
    assert openai_resp.success is False
    assert "not configured" in openai_resp.error.lower()


def test_registry_handles_missing_and_invalid_models():
    registry = ModelRegistry({})
    assert registry.is_any_model_available() is False
    assert registry.get_available_models() == []

    unknown_cfg = ModelConfig(
        model_id="unknown-provider-model",
        provider="nonexistent_provider",
        model_name="foo",
        tier=ModelTier.LIGHTWEIGHT,
    )
    registry.register_model(unknown_cfg)
    assert registry.get_best_model_for_tier(ModelTier.LIGHTWEIGHT) is None


def test_invalid_config_parsing_fallbacks():
    assert _safe_budget_mode("invalid_mode") == BudgetMode.BALANCED
    assert _safe_int("not_a_number", 10, 1) == 10
    assert _safe_int("-5", 10, 1) == 1
    assert _safe_float("bad", 0.05, 0.0) == 0.05
    assert _safe_float("-1.0", 0.05, 0.0) == 0.0


def test_placeholder_api_keys_treated_as_unconfigured():
    from config import _clean_api_key
    assert _clean_api_key("gsk_your_groq_api_key_here") == ""
    assert _clean_api_key("your_gemini_api_key_here") == ""
    assert _clean_api_key("sk-your_openai_key_here") == ""
    assert _clean_api_key("  gsk_real_key_123  ") == "gsk_real_key_123"
