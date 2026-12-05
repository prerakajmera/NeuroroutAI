from core.preprocessor import InputPreprocessor
from core.complexity_analyzer import ComplexityAnalyzer
from config import ComplexityLevel, TaskType, ModelResponse, ModelTier
from tests.conftest import StubModelAdapter


def test_empty_and_punctuation_queries():
    preprocessor = InputPreprocessor()
    analyzer = ComplexityAnalyzer()

    for raw in ["", "   ", "?"]:
        ctx = preprocessor.process(raw)
        assessment = analyzer.analyze(ctx)
        assert assessment.level == ComplexityLevel.LOW
        assert assessment.needs_math is False
        assert assessment.needs_code is False


def test_simple_factual_and_greeting():
    preprocessor = InputPreprocessor()
    analyzer = ComplexityAnalyzer()

    greeting = analyzer.analyze(preprocessor.process("Hello there"))
    assert greeting.level == ComplexityLevel.LOW
    assert greeting.task_type == TaskType.FACTUAL

    factual = analyzer.analyze(preprocessor.process("What is the capital of France?"))
    assert factual.level == ComplexityLevel.LOW
    assert factual.task_type == TaskType.FACTUAL


def test_math_classification_arithmetic_vs_symbolic():
    preprocessor = InputPreprocessor()
    analyzer = ComplexityAnalyzer()

    arith = analyzer.analyze(preprocessor.process("What is 247 times 83?"))
    assert arith.needs_math is True
    assert arith.task_type == TaskType.MATH
    assert arith.level == ComplexityLevel.LOW

    pct = analyzer.analyze(preprocessor.process("Calculate 15% of 340."))
    assert pct.needs_math is True

    symbolic = analyzer.analyze(preprocessor.process("Solve the equation x^2 - 5x + 6 = 0."))
    assert symbolic.needs_math is True
    assert symbolic.task_type == TaskType.MATH
    assert symbolic.level == ComplexityLevel.MEDIUM


def test_code_classification():
    preprocessor = InputPreprocessor()
    analyzer = ComplexityAnalyzer()

    simple_code = analyzer.analyze(preprocessor.process("Write a Python function to reverse a string."))
    assert simple_code.needs_code is True
    assert simple_code.task_type == TaskType.CODE
    assert simple_code.level == ComplexityLevel.MEDIUM

    algo_code = analyzer.analyze(
        preprocessor.process("Write a Python algorithm to implement binary search on a sorted list.")
    )
    assert algo_code.needs_code is True
    assert algo_code.level == ComplexityLevel.HIGH

    sql_compare = analyzer.analyze(preprocessor.process("Compare SQL and NoSQL databases briefly."))
    assert sql_compare.needs_code is False
    assert sql_compare.task_type == TaskType.REASONING

    sql_query = analyzer.analyze(preprocessor.process("Write a SQL query to select active users."))
    assert sql_query.needs_code is True
    assert sql_query.task_type == TaskType.CODE


def test_document_classification():
    preprocessor = InputPreprocessor()
    analyzer = ComplexityAnalyzer()

    ctx = preprocessor.process("Summarize the key points from the uploaded PDF document.")
    assessment_with_docs = analyzer.analyze(ctx, has_documents=True)
    assert assessment_with_docs.needs_retrieval is True
    assert assessment_with_docs.task_type == TaskType.DOCUMENT

    assessment_no_docs = analyzer.analyze(ctx, has_documents=False)
    assert assessment_no_docs.needs_retrieval is True
    assert assessment_no_docs.task_type == TaskType.DOCUMENT


def test_multi_step_and_critical_reasoning_not_just_length():
    preprocessor = InputPreprocessor()
    analyzer = ComplexityAnalyzer()

    high = analyzer.analyze(
        preprocessor.process("Compare the pros and cons of renewable energy versus fossil fuels.")
    )
    assert high.level == ComplexityLevel.HIGH
    assert high.task_type == TaskType.REASONING

    critical = analyzer.analyze(
        preprocessor.process(
            "Provide a comprehensive analysis of the causes and consequences of climate change, including economic, social, and environmental perspectives."
        )
    )
    assert critical.level == ComplexityLevel.CRITICAL


def test_llm_fallback_for_ambiguous_query():
    preprocessor = InputPreprocessor()
    stub = StubModelAdapter(
        "groq-llama-8b",
        ModelTier.LIGHTWEIGHT,
        responses=[
            ModelResponse(
                text='{"level": "high", "task_type": "reasoning", "reasoning_steps": 5, "needs_retrieval": false, "needs_math": false, "needs_code": false, "context_sensitivity": 0.6, "reliability_requirement": 0.8, "explanation": "Ambiguous philosophical query"}',
                model_id="groq-llama-8b",
                tokens_in=15,
                tokens_out=25,
                success=True,
            )
        ],
    )
    analyzer = ComplexityAnalyzer(lightweight_model=stub)
    result = analyzer.analyze(preprocessor.process("Explain consciousness."))
    assert len(stub.calls) == 1
    assert result.level == ComplexityLevel.HIGH
    assert result.explanation == "Ambiguous philosophical query"
