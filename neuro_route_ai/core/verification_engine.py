import re
import json

from config import (
    VerificationStrategy,
    VerificationResult,
    ModelTier,
)
from models.registry import ModelRegistry
from tools.calculator import Calculator


class VerificationEngine:
    def __init__(
        self,
        model_registry: ModelRegistry,
        calculator: Calculator = None,
        min_confidence_threshold: float = 0.5,
    ):
        self._registry = model_registry
        self._calculator = calculator
        self._min_confidence_threshold = min_confidence_threshold

    def verify(
        self,
        query: str,
        response: str,
        strategy: VerificationStrategy,
        context: str = "",
        model_id: str = "",
        tool_results: dict = None,
        rag_sources: list = None,
        min_confidence_threshold: float = None,
    ) -> VerificationResult:
        threshold = (
            min_confidence_threshold
            if min_confidence_threshold is not None
            else self._min_confidence_threshold
        )

        if tool_results and "code_executor" in tool_results:
            code_res = tool_results["code_executor"]
            if isinstance(code_res, dict) and not code_res.get("success", True):
                err = code_res.get("error") or code_res.get("stderr") or "Code execution failed"
                return VerificationResult(
                    passed=False,
                    confidence=0.2,
                    evidence_coverage=1.0,
                    issues=[f"Code execution check failed: {err}"],
                    recommendation="ESCALATE",
                    details={"code_execution": code_res},
                    model_reported_confidence=None,
                    verification_score=0.2,
                    quality_assessment="FAILED",
                    verification_method="tool_verify",
                )

        if strategy == VerificationStrategy.NONE:
            evidence_cov = self._compute_evidence_coverage(response, context, rag_sources)
            return VerificationResult(
                passed=True,
                confidence=0.0,
                evidence_coverage=evidence_cov,
                recommendation="ACCEPT",
                model_reported_confidence=None,
                verification_score=0.0,
                quality_assessment="UNVERIFIED",
                verification_method="none",
            )

        if strategy == VerificationStrategy.TOOL_VERIFY:
            return self._tool_verify(query, response, tool_results)

        if strategy == VerificationStrategy.SELF_CHECK:
            return self._self_check(query, response, model_id, context, rag_sources, threshold)

        if strategy == VerificationStrategy.CROSS_MODEL:
            return self._cross_model_check(query, response, context, model_id, rag_sources, threshold)

        return VerificationResult(
            passed=True,
            confidence=0.5,
            evidence_coverage=0.5,
            recommendation="ACCEPT",
            verification_score=0.5,
            quality_assessment="ACCEPTABLE",
            verification_method="default",
        )

    def _self_check(
        self,
        query: str,
        response: str,
        model_id: str,
        context: str,
        rag_sources: list,
        threshold: float,
    ) -> VerificationResult:
        try:
            adapter = self._registry.get_model(model_id)
        except (KeyError, Exception):
            adapter = self._registry.get_best_model_for_tier(ModelTier.LIGHTWEIGHT)
            if not adapter:
                return VerificationResult(
                    passed=True,
                    confidence=0.5,
                    evidence_coverage=self._compute_evidence_coverage(response, context, rag_sources),
                    issues=["No model available for self-check"],
                    recommendation="ACCEPT",
                    model_reported_confidence=None,
                    verification_score=0.5,
                    quality_assessment="LOW",
                    verification_method="self_check",
                )

        prompt = self._build_verification_prompt(query, response, context)
        model_response = adapter.generate(prompt, max_tokens=2048, temperature=0.0)

        if not model_response.success:
            return VerificationResult(
                passed=True,
                confidence=0.5,
                evidence_coverage=self._compute_evidence_coverage(response, context, rag_sources),
                issues=["Verification model call failed"],
                recommendation="ACCEPT",
                details={"verifier_model": adapter.config.model_id, "tokens_in": 0, "tokens_out": 0},
                model_reported_confidence=None,
                verification_score=0.5,
                quality_assessment="LOW",
                verification_method="self_check",
            )

        result = self._parse_verification_response(
            model_response.text,
            context=context,
            answer_text=response,
            rag_sources=rag_sources,
            is_self_check=True,
            threshold=threshold,
        )
        result.details.update({
            "verifier_model": adapter.config.model_id,
            "tokens_in": model_response.tokens_in,
            "tokens_out": model_response.tokens_out,
            "cost_usd": adapter.estimate_cost(model_response.tokens_in, model_response.tokens_out),
            "latency_ms": model_response.latency_ms,
        })
        return result

    def _cross_model_check(
        self,
        query: str,
        response: str,
        context: str,
        primary_model_id: str,
        rag_sources: list,
        threshold: float,
    ) -> VerificationResult:
        candidates = []
        seen_ids = set()
        for tier in (ModelTier.VERIFICATION, ModelTier.ADVANCED, ModelTier.LIGHTWEIGHT):
            for candidate in self._registry.get_models_by_tier(tier):
                cid = candidate.config.model_id
                if candidate.config.is_available and cid != primary_model_id and cid not in seen_ids:
                    candidates.append(candidate)
                    seen_ids.add(cid)

        if not candidates:
            for tier in (ModelTier.VERIFICATION, ModelTier.ADVANCED, ModelTier.LIGHTWEIGHT):
                fallback = self._registry.get_best_model_for_tier(tier)
                if fallback and fallback.config.model_id not in seen_ids:
                    candidates.append(fallback)
                    seen_ids.add(fallback.config.model_id)

        if not candidates:
            return VerificationResult(
                passed=True,
                confidence=0.5,
                evidence_coverage=self._compute_evidence_coverage(response, context, rag_sources),
                issues=["No verification model available"],
                recommendation="ACCEPT",
                model_reported_confidence=None,
                verification_score=0.5,
                quality_assessment="LOW",
                verification_method="cross_model",
            )

        prompt = self._build_verification_prompt(query, response, context)
        adapter = candidates[0]
        model_response = None
        for candidate in candidates:
            adapter = candidate
            model_response = candidate.generate(prompt, max_tokens=2048, temperature=0.0)
            if model_response.success:
                break

        if not model_response or not model_response.success:
            return VerificationResult(
                passed=True,
                confidence=0.5,
                evidence_coverage=self._compute_evidence_coverage(response, context, rag_sources),
                issues=["Cross-model verification failed"],
                recommendation="ACCEPT",
                details={"verifier_model": adapter.config.model_id, "tokens_in": 0, "tokens_out": 0},
                model_reported_confidence=None,
                verification_score=0.5,
                quality_assessment="LOW",
                verification_method="cross_model",
            )

        result = self._parse_verification_response(
            model_response.text,
            context=context,
            answer_text=response,
            rag_sources=rag_sources,
            is_self_check=False,
            threshold=threshold,
        )
        result.details.update({
            "verifier_model": adapter.config.model_id,
            "tokens_in": model_response.tokens_in,
            "tokens_out": model_response.tokens_out,
            "cost_usd": adapter.estimate_cost(model_response.tokens_in, model_response.tokens_out),
            "latency_ms": model_response.latency_ms,
        })
        return result

    def _tool_verify(self, query: str, response: str, tool_results: dict = None) -> VerificationResult:
        if tool_results and "calculator" in tool_results and tool_results["calculator"].get("success"):
            calc_result = tool_results["calculator"]
        else:
            if not self._calculator:
                return VerificationResult(
                    passed=True,
                    confidence=0.5,
                    evidence_coverage=0.5,
                    issues=["Calculator not available for tool verification"],
                    recommendation="ACCEPT",
                    verification_score=0.5,
                    quality_assessment="LOW",
                    verification_method="tool_verify",
                )

            expression = self._calculator.extract_math_from_query(query)
            if not expression:
                return VerificationResult(
                    passed=True,
                    confidence=0.6,
                    evidence_coverage=0.5,
                    issues=["No math expression found to verify"],
                    recommendation="ACCEPT",
                    verification_score=0.6,
                    quality_assessment="ACCEPTABLE",
                    verification_method="tool_verify",
                )

            calc_result = self._calculator.evaluate(expression)

        if not calc_result.get("success"):
            return VerificationResult(
                passed=True,
                confidence=0.5,
                evidence_coverage=0.3,
                issues=[f"Calculator error: {calc_result.get('error', 'unknown')}"],
                recommendation="ACCEPT",
                verification_score=0.5,
                quality_assessment="LOW",
                verification_method="tool_verify",
            )

        expected = str(calc_result["result"])
        response_lower = response.lower().replace(",", "")

        if expected in response_lower or self._numbers_match(expected, response) or self._symbolic_expressions_match(expected, response):
            return VerificationResult(
                passed=True,
                confidence=0.95,
                evidence_coverage=1.0,
                recommendation="ACCEPT",
                details={"calculator_result": expected, "match": True},
                model_reported_confidence=None,
                verification_score=0.95,
                quality_assessment="HIGH",
                verification_method="tool_verify",
            )

        return VerificationResult(
            passed=False,
            confidence=0.2,
            evidence_coverage=1.0,
            issues=[f"Calculator result ({expected}) not found in response"],
            recommendation="ESCALATE",
            details={"calculator_result": expected, "match": False},
            model_reported_confidence=None,
            verification_score=0.2,
            quality_assessment="FAILED",
            verification_method="tool_verify",
        )

    def _numbers_match(self, expected: str, response: str) -> bool:
        try:
            expected_num = float(expected)
            numbers_in_response = re.findall(r'[-+]?\d*\.?\d+', response.replace(",", ""))
            for num_str in numbers_in_response:
                try:
                    if abs(float(num_str) - expected_num) < 0.05:
                        return True
                except ValueError:
                    continue
        except ValueError:
            pass
        return False

    def _symbolic_expressions_match(self, expected: str, response: str) -> bool:
        if not self._calculator:
            return False
        try:
            target_expr = self._calculator._safe_parse_sympy(expected.replace("^", "**"))
        except Exception:
            return False

        candidates = []
        cleaned = response
        superscript_map = {
            "⁰": "**0", "¹": "**1", "²": "**2", "³": "**3", "⁴": "**4",
            "⁵": "**5", "⁶": "**6", "⁷": "**7", "⁸": "**8", "⁹": "**9",
        }
        for sup, rep in superscript_map.items():
            cleaned = cleaned.replace(sup, rep)
        cleaned = cleaned.replace("−", "-").replace("–", "-")

        for match in re.finditer(r"=\s*([^\n\r\$\\\]]+)", cleaned):
            candidates.append(match.group(1))
        for match in re.finditer(r"\\\((.+?)\\\)|\\\[(.+?)\\\]|\$\$(.+?)\$\$|\$(.+?)\$", cleaned, re.DOTALL):
            inner = next((g for g in match.groups() if g is not None), "")
            if "=" in inner:
                candidates.append(inner.split("=")[-1])
            elif inner:
                candidates.append(inner)

        for raw_cand in candidates:
            norm = raw_cand.strip().rstrip(".,;:")
            norm = re.sub(r"\\(?:left|right|bigl|bigr|Bigl|Bigr|displaystyle|text\{[^}]*\}|,|;|\s)", " ", norm)
            norm = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", norm)
            norm = re.sub(r"\^\{([^{}]+)\}", r"**(\1)", norm)
            norm = norm.replace("\\cdot", "*").replace("\\times", "*").replace("^", "**")
            norm = norm.replace("{", "(").replace("}", ")")
            norm = re.sub(r"\s+", "", norm)
            if not norm or len(norm) > 120:
                continue
            try:
                cand_expr = self._calculator._safe_parse_sympy(norm)
                from sympy import simplify
                if simplify(cand_expr - target_expr) == 0:
                    return True
            except Exception:
                continue
        return False

    def _compute_evidence_coverage(self, response: str, context: str, rag_sources: list = None) -> float:
        if not context:
            return 0.5
        context_tokens = set(re.findall(r'\b[a-zA-Z]{4,}\b', context.lower()))
        response_tokens = set(re.findall(r'\b[a-zA-Z]{4,}\b', response.lower()))
        if not response_tokens or not context_tokens:
            return 0.3
        overlap_ratio = len(response_tokens & context_tokens) / max(1, min(len(response_tokens), 40))
        avg_rag_score = 0.0
        if rag_sources:
            avg_rag_score = sum(s.get("score", 0.0) for s in rag_sources) / len(rag_sources)
        coverage = min(1.0, 0.5 * min(1.0, overlap_ratio) + 0.5 * max(avg_rag_score, 0.3))
        return round(coverage, 3)

    def _build_verification_prompt(self, query: str, response: str, context: str) -> str:
        context_section = f"\nContext provided:\n{context}\n" if context else ""

        return f"""Evaluate this answer critically. Output ONLY one compact JSON object on a single line with no markdown fences or extra text.

Question: {query}
{context_section}
Answer: {response}

Evaluate:
1. Does the answer address the question? (true/false)
2. Are there factual errors or hallucinations? (list or empty)
3. Is important information missing? (true/false)
4. Reported confidence score (0-10)
5. Independent verification score (0-10)

Return JSON:
{{"addresses_question": true, "factual_errors": [], "missing_info": false, "confidence": 8, "verification_score": 8, "issues": [], "recommendation": "ACCEPT"}}"""

    def _parse_verification_response(
        self,
        verifier_output: str,
        context: str = "",
        answer_text: str = "",
        rag_sources: list = None,
        is_self_check: bool = True,
        threshold: float = 0.5,
    ) -> VerificationResult:
        computed_evidence = self._compute_evidence_coverage(answer_text, context, rag_sources)

        try:
            json_match = re.search(r'\{.*\}', verifier_output, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                reported_raw = float(data.get("confidence", 5)) / 10.0
                model_reported = max(0.0, min(1.0, reported_raw)) if is_self_check else None

                ver_raw = float(data.get("verification_score", data.get("confidence", 5))) / 10.0
                verification_score = max(0.0, min(1.0, ver_raw))
                if is_self_check:
                    verification_score = round(min(verification_score, 0.85 * verification_score + 0.15 * computed_evidence), 3)

                addresses = bool(data.get("addresses_question", True))
                issues = list(data.get("issues", [])) + list(data.get("factual_errors", []))
                missing = bool(data.get("missing_info", False))
                recommendation = str(data.get("recommendation", "ACCEPT")).upper()

                if missing:
                    issues.append("Important information may be missing")

                evidence_coverage = computed_evidence if context else (0.8 if addresses and not missing else 0.45)

                passed = (
                    addresses
                    and verification_score >= threshold
                    and recommendation not in ("ESCALATE", "RETRY", "REJECT", "REVISE", "FAIL")
                )
                if not passed and not issues:
                    if not addresses:
                        issues.append("Response did not directly address the question")
                    elif recommendation in ("ESCALATE", "RETRY", "REJECT", "REVISE", "FAIL"):
                        issues.append(f"Verifier recommended {recommendation}")
                    else:
                        issues.append(f"Verification score {verification_score:.2f} below threshold {threshold:.2f}")

                method = "self_check" if is_self_check else "cross_model"
                quality = "FAILED" if not passed else (
                    "HIGH" if verification_score >= 0.8 and evidence_coverage >= 0.65 else
                    "ACCEPTABLE" if verification_score >= 0.5 else "LOW"
                )

                return VerificationResult(
                    passed=passed,
                    confidence=verification_score,
                    evidence_coverage=evidence_coverage,
                    issues=[str(i) for i in issues if i],
                    recommendation=recommendation if not passed else "ACCEPT",
                    model_reported_confidence=model_reported,
                    verification_score=verification_score,
                    quality_assessment=quality,
                    verification_method=method,
                )
        except (json.JSONDecodeError, ValueError, TypeError):
            pass

        method = "self_check" if is_self_check else "cross_model"
        score_match = re.search(r'"verification_score"\s*:\s*(\d+(?:\.\d+)?)', verifier_output)
        if score_match:
            extracted_score = max(0.0, min(1.0, float(score_match.group(1)) / 10.0))
            bad_rec = any(tok in verifier_output.upper() for tok in ("ESCALATE", "RETRY", "REJECT", "REVISE"))
            passed = extracted_score >= threshold and not bad_rec
            issues = ["Parsed verification score from partial output"]
            if not passed:
                issues.append(f"Verification score {extracted_score:.2f} below threshold {threshold:.2f}")
            return VerificationResult(
                passed=passed,
                confidence=extracted_score,
                evidence_coverage=computed_evidence,
                issues=issues,
                recommendation="ACCEPT" if passed else "ESCALATE",
                model_reported_confidence=None,
                verification_score=extracted_score,
                quality_assessment="ACCEPTABLE" if passed else "FAILED",
                verification_method=method,
            )

        return VerificationResult(
            passed=0.45 >= threshold,
            confidence=0.45,
            evidence_coverage=computed_evidence,
            issues=["Could not parse verification response"],
            recommendation="ACCEPT" if 0.45 >= threshold else "ESCALATE",
            model_reported_confidence=None,
            verification_score=0.45,
            quality_assessment="UNPARSED" if 0.45 >= threshold else "FAILED",
            verification_method=method,
        )
