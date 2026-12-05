import json
import re
import time
from pathlib import Path

from config import BudgetMode, MODEL_CONFIGS
from core.execution_engine import ExecutionEngine
from benchmark.fixed_pipeline import FixedPipeline
from tools.calculator import Calculator


class BenchmarkRunner:
    def __init__(
        self,
        execution_engine: ExecutionEngine,
        fixed_pipeline: FixedPipeline,
        test_dataset_path: str = None,
        judge_adapter=None,
    ):
        self._engine = execution_engine
        self._fixed = fixed_pipeline
        self._judge = judge_adapter
        self._calculator = Calculator()
        if test_dataset_path:
            self._dataset_path = test_dataset_path
        else:
            self._dataset_path = str(
                Path(__file__).parent / "test_dataset.json"
            )

    def _load_dataset(self) -> list:
        with open(self._dataset_path, "r", encoding="utf-8") as f:
            return json.load(f)

    def _estimate_reference_cost(self, model_id: str, tokens_in: int, tokens_out: int) -> float:
        cfg = MODEL_CONFIGS.get(model_id)
        if not cfg:
            return 0.0
        return (
            (tokens_in / 1000.0) * cfg.reference_cost_per_1k_input_tokens
            + (tokens_out / 1000.0) * cfg.reference_cost_per_1k_output_tokens
        )

    def _estimate_neuroroute_reference_cost(self, trace_entries: list) -> float:
        total = 0.0
        for entry in trace_entries:
            is_model = (
                entry.component in ("model", "llm", "inference")
                or bool(entry.details.get("is_model_call"))
            )
            if is_model:
                mid = entry.details.get("model_id", "")
                total += self._estimate_reference_cost(mid, entry.tokens_in, entry.tokens_out)
        return total

    def _answer_contains_math_result(self, expected: str, answer: str) -> bool:
        cleaned = answer.replace(",", "")
        if expected in cleaned:
            return True
        if expected.startswith("[") and expected.endswith("]"):
            parts = [p.strip() for p in expected[1:-1].split(",") if p.strip()]
            return bool(parts) and all(part in cleaned for part in parts)
        try:
            expected_num = float(expected)
            for num_str in re.findall(r'[-+]?\d*\.?\d+', cleaned):
                try:
                    if abs(float(num_str) - expected_num) < 0.05:
                        return True
                except ValueError:
                    continue
        except ValueError:
            pass
        return False

    def _score_answer_quality(self, query: str, category: str, fixed_ans: str, neuro_ans: str) -> tuple:
        if category in ("math_arithmetic", "math_symbolic"):
            expr = self._calculator.extract_math_from_query(query)
            if expr:
                calc_res = self._calculator.evaluate(expr)
                if calc_res.get("success"):
                    expected = str(calc_res["result"])
                    f_ok = self._answer_contains_math_result(expected, fixed_ans)
                    n_ok = self._answer_contains_math_result(expected, neuro_ans)
                    return (5.0 if f_ok else 1.0, 5.0 if n_ok else 1.0)

        if not self._judge:
            return (None, None)

        prompt = f"""Rate both answers on accuracy, completeness, and clarity from 1 to 5. Return ONLY one single-line JSON object with no markdown: {{"fixed_score": 4, "neuro_score": 4}}

Question: {query}
Answer A: {fixed_ans[:600]}
Answer B: {neuro_ans[:600]}"""

        resp = self._judge.generate(prompt, max_tokens=1024, temperature=0.0)
        if not resp.success:
            return (None, None)

        try:
            match = re.search(r'\{.*\}', resp.text, re.DOTALL)
            if match:
                data = json.loads(match.group())
                f_score = max(1.0, min(5.0, float(data.get("fixed_score", 3))))
                n_score = max(1.0, min(5.0, float(data.get("neuro_score", 3))))
                return (f_score, n_score)
        except (json.JSONDecodeError, ValueError, TypeError):
            pass
        return (None, None)

    def run_benchmark(self, delay_seconds: float = 2.0, progress_callback=None, score_quality: bool = False) -> dict:
        dataset = self._load_dataset()
        return self.run_partial(0, len(dataset), delay_seconds, progress_callback=progress_callback, score_quality=score_quality)

    def run_partial(
        self,
        start: int,
        end: int,
        delay_seconds: float = 2.0,
        progress_callback=None,
        score_quality: bool = False,
    ) -> dict:
        dataset = self._load_dataset()
        subset = dataset[start:end]

        fixed_results = []
        neuroroute_results = []
        total_items = len(subset)

        for i, item in enumerate(subset):
            query = item["query"]
            category = item.get("category", "unknown")
            expected_route = item.get("expected_route", "unknown")
            expected_complexity = item.get("expected_complexity", "unknown")

            fixed_result = {
                "query": query,
                "category": category,
                "id": item["id"],
                "expected_route": expected_route,
                "expected_complexity": expected_complexity,
            }
            try:
                result = self._fixed.execute(query)
                result["reference_cost_usd"] = self._estimate_reference_cost(
                    result.get("model_id", ""),
                    result.get("tokens_in", 0),
                    result.get("tokens_out", 0),
                )
                fixed_result.update(result)
            except Exception as e:
                fixed_result.update({
                    "response": "",
                    "latency_ms": 0,
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "cost_usd": 0,
                    "reference_cost_usd": 0.0,
                    "model_calls": 0,
                    "success": False,
                    "error": str(e),
                })
            fixed_results.append(fixed_result)

            if delay_seconds > 0:
                time.sleep(delay_seconds)

            neuro_result = {
                "query": query,
                "category": category,
                "id": item["id"],
                "expected_route": expected_route,
                "expected_complexity": expected_complexity,
            }
            try:
                result = self._engine.execute(query, budget_mode=BudgetMode.BALANCED)
                ref_cost = self._estimate_neuroroute_reference_cost(result.trace)
                neuro_result.update({
                    "response": result.response,
                    "latency_ms": result.total_latency_ms,
                    "tokens_in": result.total_tokens_in,
                    "tokens_out": result.total_tokens_out,
                    "cost_usd": result.total_cost_usd,
                    "reference_cost_usd": ref_cost,
                    "model_calls": result.total_model_calls,
                    "tool_calls": result.total_tool_calls,
                    "route_type": result.route_plan.route_type.value if result.route_plan else "unknown",
                    "complexity_level": result.complexity.level.value if result.complexity else "unknown",
                    "primary_model": result.route_plan.primary_model_id if result.route_plan else "unknown",
                    "verification_passed": (
                        result.verification.passed
                        if result.verification and result.verification.verification_method != "none"
                        else None
                    ),
                    "verification_confidence": (
                        result.verification.verification_score
                        if result.verification and result.verification.verification_method != "none"
                        else None
                    ),
                    "escalation_count": len(result.escalation_events),
                    "success": result.success,
                    "error": result.error,
                })
            except Exception as e:
                neuro_result.update({
                    "response": "",
                    "latency_ms": 0,
                    "tokens_in": 0,
                    "tokens_out": 0,
                    "cost_usd": 0,
                    "reference_cost_usd": 0.0,
                    "model_calls": 0,
                    "tool_calls": 0,
                    "route_type": "unknown",
                    "complexity_level": "unknown",
                    "success": False,
                    "error": str(e),
                })

            if score_quality and fixed_result.get("success") and neuro_result.get("success"):
                f_score, n_score = self._score_answer_quality(
                    query,
                    category,
                    fixed_result.get("response", ""),
                    neuro_result.get("response", ""),
                )
                fixed_result["quality_score"] = f_score
                neuro_result["quality_score"] = n_score

            neuroroute_results.append(neuro_result)

            if progress_callback:
                progress_callback(i + 1, total_items, item)

            if delay_seconds > 0 and i + 1 < total_items:
                time.sleep(delay_seconds)

        return {
            "fixed_results": fixed_results,
            "neuroroute_results": neuroroute_results,
            "dataset_size": len(subset),
            "start_index": start,
            "end_index": end,
        }
