from config import ModelConfig, TraceEntry, BudgetConstraints, MODEL_CONFIGS


class CostTracker:
    def __init__(self):
        self._cost_table = {}
        for model_id, config in MODEL_CONFIGS.items():
            self._cost_table[model_id] = {
                "input": config.cost_per_1k_input_tokens,
                "output": config.cost_per_1k_output_tokens,
            }

    def estimate_cost(self, model_id: str, tokens_in: int, tokens_out: int) -> float:
        costs = self._cost_table.get(model_id, {"input": 0.0, "output": 0.0})
        input_cost = (tokens_in / 1000.0) * costs["input"]
        output_cost = (tokens_out / 1000.0) * costs["output"]
        return input_cost + output_cost

    def format_cost(self, cost_usd: float) -> str:
        if cost_usd == 0:
            return "$0.00"
        if cost_usd < 0.001:
            return f"${cost_usd:.6f}"
        if cost_usd < 0.01:
            return f"${cost_usd:.4f}"
        return f"${cost_usd:.4f}"

    def get_model_cost_summary(self, traces: list) -> dict:
        summary = {}
        for trace in traces:
            component = trace.component if hasattr(trace, "component") else trace.get("component", "")
            if component in ("model", "llm", "inference"):
                cost = trace.estimated_cost_usd if hasattr(trace, "estimated_cost_usd") else trace.get("estimated_cost_usd", 0)
                model = trace.details.get("model_id", "unknown") if hasattr(trace, "details") else "unknown"
                if model not in summary:
                    summary[model] = {"total_cost": 0.0, "calls": 0}
                summary[model]["total_cost"] += cost
                summary[model]["calls"] += 1
        return summary

    def is_within_budget(self, current_cost: float, budget: BudgetConstraints) -> bool:
        return current_cost < budget.max_cost_usd
