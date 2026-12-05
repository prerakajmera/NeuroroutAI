from config import ModelResponse, ModelTier, VerificationStrategy
from core.verification_engine import VerificationEngine
from models.registry import ModelRegistry
from tools.calculator import Calculator
from tests.conftest import StubModelAdapter


def test_none_verification_is_marked_unverified():
    registry = ModelRegistry({})
    verifier = VerificationEngine(registry, Calculator())
    result = verifier.verify("What is 5+5?", "10", VerificationStrategy.NONE)
    assert result.passed is True
    assert result.quality_assessment == "UNVERIFIED"
    assert result.model_reported_confidence is None


def test_tool_verification_passes_and_fails_accurately():
    registry = ModelRegistry({})
    verifier = VerificationEngine(registry, Calculator())

    good = verifier.verify("What is 247 times 83?", "The answer is 20,501.", VerificationStrategy.TOOL_VERIFY)
    assert good.passed is True
    assert good.verification_score >= 0.9
    assert good.quality_assessment == "HIGH"

    bad = verifier.verify("What is 247 times 83?", "The answer is 19,000.", VerificationStrategy.TOOL_VERIFY)
    assert bad.passed is False
    assert bad.verification_score < 0.5
    assert bad.quality_assessment == "FAILED"
    assert bad.recommendation == "ESCALATE"


def test_code_execution_failure_fails_verification():
    registry = ModelRegistry({})
    verifier = VerificationEngine(registry, Calculator())

    result = verifier.verify(
        "Write python code",
        "```python\n1/0\n```",
        VerificationStrategy.SELF_CHECK,
        tool_results={"code_executor": {"success": False, "error": "ZeroDivisionError"}},
    )
    assert result.passed is False
    assert result.quality_assessment == "FAILED"


def test_cross_model_verification_uses_distinct_model_and_separates_indicators():
    registry = ModelRegistry({})
    primary = StubModelAdapter("groq-llama-8b", ModelTier.LIGHTWEIGHT, available=True)
    verifier_model = StubModelAdapter(
        "groq-llama-70b",
        ModelTier.VERIFICATION,
        available=True,
        responses=[
            ModelResponse(
                text='{"addresses_question": true, "factual_errors": ["Incorrect date"], "missing_info": true, "confidence": 9, "verification_score": 3, "issues": ["Hallucinated detail"], "recommendation": "ESCALATE"}',
                model_id="groq-llama-70b",
                tokens_in=50,
                tokens_out=40,
                success=True,
            )
        ],
    )
    registry.register_model(primary.config, primary)
    registry.register_model(verifier_model.config, verifier_model)

    verifier = VerificationEngine(registry, Calculator())
    result = verifier.verify(
        "Explain event X",
        "Event X happened in 1999.",
        VerificationStrategy.CROSS_MODEL,
        context="Event X happened in 2020 according to official records.",
        model_id="groq-llama-8b",
    )

    assert len(verifier_model.calls) == 1
    assert len(primary.calls) == 0
    assert result.model_reported_confidence is None
    assert result.verification_score == 0.3
    assert result.passed is False
    assert result.quality_assessment == "FAILED"


def test_self_check_populates_model_reported_confidence_and_handles_unparsed():
    registry = ModelRegistry({})
    primary = StubModelAdapter(
        "groq-llama-8b",
        ModelTier.LIGHTWEIGHT,
        available=True,
        responses=[
            ModelResponse(
                text='{"addresses_question": true, "factual_errors": [], "missing_info": false, "confidence": 8, "verification_score": 8, "issues": [], "recommendation": "ACCEPT"}',
                model_id="groq-llama-8b",
                tokens_in=20,
                tokens_out=20,
                success=True,
            ),
            ModelResponse(
                text="Not valid json at all",
                model_id="groq-llama-8b",
                tokens_in=20,
                tokens_out=10,
                success=True,
            ),
        ],
    )
    registry.register_model(primary.config, primary)
    verifier = VerificationEngine(registry, Calculator())

    parsed = verifier.verify("Question", "Answer", VerificationStrategy.SELF_CHECK, model_id="groq-llama-8b")
    assert parsed.model_reported_confidence == 0.8
    assert parsed.passed is True

    unparsed = verifier.verify("Question", "Answer", VerificationStrategy.SELF_CHECK, model_id="groq-llama-8b", min_confidence_threshold=0.6)
    assert unparsed.passed is False
    assert unparsed.quality_assessment == "FAILED"


def test_tool_verification_matches_latex_and_unicode_symbolic_math():
    registry = ModelRegistry({})
    verifier = VerificationEngine(registry, Calculator())

    latex_res = verifier.verify(
        "Differentiate x^3 + 2x^2 - 5x + 1",
        r"\[ \frac{d}{dx}\bigl(x^{3}+2x^{2}-5x+1\bigr)=3x^{2}+4x-5. \]",
        VerificationStrategy.TOOL_VERIFY,
    )
    assert latex_res.passed is True
    assert latex_res.verification_score >= 0.9

    unicode_res = verifier.verify(
        "Differentiate x^3 + 2x^2 - 5x + 1",
        "The derivative is = 3x² + 4x - 5.",
        VerificationStrategy.TOOL_VERIFY,
    )
    assert unicode_res.passed is True


def test_verification_rejects_revise_and_populates_threshold_issue():
    registry = ModelRegistry({})
    verifier_model = StubModelAdapter(
        "groq-llama-8b",
        ModelTier.LIGHTWEIGHT,
        available=True,
        responses=[
            ModelResponse(
                text='{"addresses_question": true, "factual_errors": [], "missing_info": false, "confidence": 7, "verification_score": 7, "issues": [], "recommendation": "REJECT"}',
                model_id="groq-llama-8b",
                success=True,
            ),
            ModelResponse(
                text='{"addresses_question": true, "factual_errors": [], "missing_info": false, "confidence": 9, "verification_score": 9, "issues": [], "recommendation": "ACCEPT"}',
                model_id="groq-llama-8b",
                success=True,
            ),
        ],
    )
    registry.register_model(verifier_model.config, verifier_model)
    verifier = VerificationEngine(registry, Calculator())

    rejected = verifier.verify("Question", "Answer", VerificationStrategy.SELF_CHECK, model_id="groq-llama-8b")
    assert rejected.passed is False
    assert any("REJECT" in i for i in rejected.issues)

    below_thresh = verifier.verify(
        "Question",
        "Answer",
        VerificationStrategy.SELF_CHECK,
        model_id="groq-llama-8b",
        min_confidence_threshold=0.95,
    )
    assert below_thresh.passed is False
    assert len(below_thresh.issues) >= 1
