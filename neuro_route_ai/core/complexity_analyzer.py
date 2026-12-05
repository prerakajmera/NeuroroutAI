import re
import json

from config import (
    QueryContext,
    ComplexityAssessment,
    ComplexityLevel,
    TaskType,
)
from models.base_model import BaseModelAdapter


class ComplexityAnalyzer:
    GREETING_PATTERNS = [
        r'^(hi|hello|hey|greetings|good\s+(morning|afternoon|evening)|howdy|sup|yo)\b',
    ]

    SIMPLE_FACTUAL_PATTERNS = [
        r'^(what|who|when|where|which)\b',
        r'^(define|tell me about|name)\b',
    ]

    MULTI_STEP_INDICATORS = [
        r'\b(compare|contrast|analyze|evaluate|assess|examine)\b',
        r'\b(explain\s+why|explain\s+how|reason|reasoning|why)\b',
        r'\b(step\s+by\s+step|pros?\s+and\s+cons?|advantages?\s+and\s+disadvantages?|trade-?offs?)\b',
        r'\b(relationship\s+between|differences?\s+between|similarities?\s+between)\b',
        r'\b(impact|implications?|consequences?|effects?|effectiveness)\s+of\b',
        r'\b(argue|debate|discuss|critique|review)\b',
        r'\bif\b.*\bthen\b|\bimplies\b|\bconclude\b',
    ]

    CRITICAL_INDICATORS = [
        r'\b(comprehensive|exhaustive|thorough|detailed)\s+(analysis|review|report|assessment)\b',
        r'\b(research\s+paper|academic|peer.?reviewed)\b',
        r'\b(multiple\s+perspectives?|all\s+aspects?|historical\s+context\s+and\s+future)\b',
        r'\b(economic,\s*social,\s*and\s*environmental)\b',
        r'\bciting\s+multiple\b',
        r'\btell me everything\b',
    ]

    def __init__(self, lightweight_model: BaseModelAdapter = None):
        self._lightweight_model = lightweight_model
        self.last_llm_response = None

    def analyze(
        self,
        context: QueryContext,
        has_documents: bool = False,
        allow_llm_fallback: bool = True,
    ) -> ComplexityAssessment:
        self.last_llm_response = None
        assessment, confidence = self._rule_based_classify(context, has_documents)

        if allow_llm_fallback and confidence < 0.7 and self._lightweight_model:
            try:
                llm_assessment = self._llm_classify(context, has_documents)
                if llm_assessment:
                    return llm_assessment
            except Exception:
                pass

        return assessment

    def _rule_based_classify(self, context: QueryContext, has_documents: bool) -> tuple:
        text = context.cleaned_text.lower()
        word_count = context.word_count

        if not text or word_count == 0 or len(re.sub(r'[^\w]', '', text)) == 0:
            return (
                ComplexityAssessment(
                    level=ComplexityLevel.LOW,
                    task_type=TaskType.FACTUAL,
                    reasoning_steps=1,
                    needs_retrieval=False,
                    needs_math=False,
                    needs_code=False,
                    context_sensitivity=0.0,
                    reliability_requirement=0.2,
                    explanation="Empty or punctuation-only input",
                ),
                0.95,
            )

        if any(re.search(p, text) for p in self.GREETING_PATTERNS) and word_count < 8:
            return (
                ComplexityAssessment(
                    level=ComplexityLevel.LOW,
                    task_type=TaskType.FACTUAL,
                    reasoning_steps=1,
                    needs_retrieval=False,
                    needs_math=False,
                    needs_code=False,
                    context_sensitivity=0.0,
                    reliability_requirement=0.2,
                    explanation="Simple greeting detected",
                ),
                0.95,
            )

        if context.has_math_expression:
            return self._classify_math(text, word_count)

        if context.has_code_block:
            return self._classify_code(text, word_count)

        if context.has_document_reference:
            return self._classify_document(text, word_count, has_documents)

        critical_matches = sum(1 for p in self.CRITICAL_INDICATORS if re.search(p, text))
        if critical_matches >= 1:
            return (
                ComplexityAssessment(
                    level=ComplexityLevel.CRITICAL,
                    task_type=TaskType.REASONING,
                    reasoning_steps=8,
                    needs_retrieval=has_documents,
                    needs_math=False,
                    needs_code=False,
                    context_sensitivity=0.7,
                    reliability_requirement=0.9,
                    explanation="Critical multi-faceted analysis required",
                ),
                0.85,
            )

        multi_step_count = sum(1 for p in self.MULTI_STEP_INDICATORS if re.search(p, text))
        clause_count = len([c for c in re.split(r'[,;]|\band\b|\bbut\b|\bbecause\b', text) if c.strip()])

        if multi_step_count >= 2 or (multi_step_count >= 1 and (clause_count >= 2 or word_count > 12)):
            return (
                ComplexityAssessment(
                    level=ComplexityLevel.HIGH,
                    task_type=TaskType.REASONING,
                    reasoning_steps=5 + multi_step_count,
                    needs_retrieval=has_documents and context.has_document_reference,
                    needs_math=False,
                    needs_code=False,
                    context_sensitivity=0.5,
                    reliability_requirement=0.75,
                    explanation="Multi-step analytical reasoning detected",
                ),
                0.8,
            )

        if multi_step_count == 1:
            return (
                ComplexityAssessment(
                    level=ComplexityLevel.HIGH,
                    task_type=TaskType.REASONING,
                    reasoning_steps=4,
                    needs_retrieval=False,
                    needs_math=False,
                    needs_code=False,
                    context_sensitivity=0.4,
                    reliability_requirement=0.7,
                    explanation="Analytical or comparative reasoning requested",
                ),
                0.75,
            )

        creative_patterns = [
            r'\b(write|create|compose|generate|draft|invent|suggest)\b.*\b(poem|story|haiku|essay|song|joke|name|slogan)\b'
        ]
        if any(re.search(p, text) for p in creative_patterns):
            level = ComplexityLevel.LOW if clause_count <= 2 else ComplexityLevel.MEDIUM
            return (
                ComplexityAssessment(
                    level=level,
                    task_type=TaskType.CREATIVE,
                    reasoning_steps=2,
                    needs_retrieval=False,
                    needs_math=False,
                    needs_code=False,
                    context_sensitivity=0.2,
                    reliability_requirement=0.3,
                    explanation="Creative generation task detected",
                ),
                0.85,
            )

        if (
            any(re.search(p, text) for p in self.SIMPLE_FACTUAL_PATTERNS)
            and clause_count <= 2
            and multi_step_count == 0
            and word_count <= 14
        ):
            return (
                ComplexityAssessment(
                    level=ComplexityLevel.LOW,
                    task_type=TaskType.FACTUAL,
                    reasoning_steps=1,
                    needs_retrieval=False,
                    needs_math=False,
                    needs_code=False,
                    context_sensitivity=0.1,
                    reliability_requirement=0.5,
                    explanation="Direct factual lookup question",
                ),
                0.85,
            )

        if clause_count <= 1 and not context.has_question_mark:
            return (
                ComplexityAssessment(
                    level=ComplexityLevel.LOW,
                    task_type=TaskType.FACTUAL,
                    reasoning_steps=1,
                    needs_retrieval=False,
                    needs_math=False,
                    needs_code=False,
                    context_sensitivity=0.2,
                    reliability_requirement=0.4,
                    explanation="Single-clause direct query",
                ),
                0.65,
            )

        if clause_count >= 3:
            return (
                ComplexityAssessment(
                    level=ComplexityLevel.HIGH,
                    task_type=TaskType.REASONING,
                    reasoning_steps=5,
                    needs_retrieval=has_documents and context.has_document_reference,
                    needs_math=False,
                    needs_code=False,
                    context_sensitivity=0.5,
                    reliability_requirement=0.7,
                    explanation="Multi-clause query requiring structured reasoning",
                ),
                0.6,
            )

        return (
            ComplexityAssessment(
                level=ComplexityLevel.MEDIUM,
                task_type=TaskType.REASONING,
                reasoning_steps=3,
                needs_retrieval=has_documents and context.has_document_reference,
                needs_math=False,
                needs_code=False,
                context_sensitivity=0.3,
                reliability_requirement=0.5,
                explanation="Moderate reasoning task",
            ),
            0.55,
        )

    def _classify_math(self, text: str, word_count: int) -> tuple:
        advanced_math = any(
            kw in text
            for kw in ["integral", "integrate", "derivative", "differentiate", "solve", "equation", "simplify", "matrix", "eigenvalue"]
        )

        if advanced_math:
            return (
                ComplexityAssessment(
                    level=ComplexityLevel.MEDIUM,
                    task_type=TaskType.MATH,
                    reasoning_steps=4,
                    needs_retrieval=False,
                    needs_math=True,
                    needs_code=False,
                    context_sensitivity=0.1,
                    reliability_requirement=0.95,
                    explanation="Symbolic or algebraic mathematical computation",
                ),
                0.9,
            )

        return (
            ComplexityAssessment(
                level=ComplexityLevel.LOW,
                task_type=TaskType.MATH,
                reasoning_steps=1,
                needs_retrieval=False,
                needs_math=True,
                needs_code=False,
                context_sensitivity=0.0,
                reliability_requirement=0.95,
                explanation="Arithmetic computation requiring calculator verification",
            ),
            0.9,
        )

    def _classify_code(self, text: str, word_count: int) -> tuple:
        complex_code = any(
            kw in text
            for kw in ["algorithm", "optimize", "data structure", "design pattern", "architecture", "refactor", "debug", "binary search", "linked list", "class"]
        )

        if complex_code:
            return (
                ComplexityAssessment(
                    level=ComplexityLevel.HIGH,
                    task_type=TaskType.CODE,
                    reasoning_steps=6,
                    needs_retrieval=False,
                    needs_math=False,
                    needs_code=True,
                    context_sensitivity=0.3,
                    reliability_requirement=0.85,
                    explanation="Complex coding or algorithmic task",
                ),
                0.85,
            )

        return (
            ComplexityAssessment(
                level=ComplexityLevel.MEDIUM,
                task_type=TaskType.CODE,
                reasoning_steps=3,
                needs_retrieval=False,
                needs_math=False,
                needs_code=True,
                context_sensitivity=0.2,
                reliability_requirement=0.75,
                explanation="Standard code generation or execution task",
            ),
            0.85,
        )

    def _classify_document(self, text: str, word_count: int, has_documents: bool) -> tuple:
        explanation = (
            "Document-based query requiring RAG retrieval"
            if has_documents
            else "Document-based query detected (no documents currently loaded)"
        )
        return (
            ComplexityAssessment(
                level=ComplexityLevel.MEDIUM,
                task_type=TaskType.DOCUMENT,
                reasoning_steps=3,
                needs_retrieval=True,
                needs_math=False,
                needs_code=False,
                context_sensitivity=0.85,
                reliability_requirement=0.8,
                explanation=explanation,
            ),
            0.9,
        )

    def _llm_classify(self, context: QueryContext, has_documents: bool) -> ComplexityAssessment:
        prompt = f"""Classify this query. Return ONLY valid JSON with these exact fields:
{{"level": "low|medium|high|critical", "task_type": "factual|math|code|document|reasoning|creative", "reasoning_steps": 1, "needs_retrieval": false, "needs_math": false, "needs_code": false, "context_sensitivity": 0.5, "reliability_requirement": 0.5, "explanation": "brief reason"}}

Documents uploaded: {has_documents}
Query: {context.cleaned_text}"""

        response = self._lightweight_model.generate(prompt, max_tokens=256, temperature=0.1)
        self.last_llm_response = response

        if not response.success:
            return None

        try:
            text = response.text.strip()
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                return ComplexityAssessment(
                    level=ComplexityLevel(data.get("level", "medium")),
                    task_type=TaskType(data.get("task_type", "reasoning")),
                    reasoning_steps=int(data.get("reasoning_steps", 3)),
                    needs_retrieval=bool(data.get("needs_retrieval", False)),
                    needs_math=bool(data.get("needs_math", False)),
                    needs_code=bool(data.get("needs_code", False)),
                    context_sensitivity=float(data.get("context_sensitivity", 0.5)),
                    reliability_requirement=float(data.get("reliability_requirement", 0.5)),
                    explanation=data.get("explanation", "LLM-classified"),
                )
        except (json.JSONDecodeError, ValueError, KeyError):
            return None

        return None
