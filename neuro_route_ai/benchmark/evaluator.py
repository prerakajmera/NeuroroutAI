import pandas as pd
import plotly.express as px
import plotly.graph_objects as go


class BenchmarkEvaluator:
    def __init__(self, benchmark_results: dict):
        self._results = benchmark_results
        self._fixed = benchmark_results.get("fixed_results", [])
        self._neuro = benchmark_results.get("neuroroute_results", [])

    def _is_route_match(self, expected: str, actual: str) -> bool:
        if not expected or expected == "unknown":
            return False
        if actual == expected:
            return True
        if expected == "rag" and actual == "hybrid":
            return True
        if expected == "advanced" and actual == "multi_model":
            return True
        return False

    def compute_metrics(self) -> dict:
        fixed_successful = [r for r in self._fixed if r.get("success")]
        neuro_successful = [r for r in self._neuro if r.get("success")]

        fixed_avg_latency = (
            sum(r["latency_ms"] for r in fixed_successful) / len(fixed_successful)
            if fixed_successful
            else 0
        )
        neuro_avg_latency = (
            sum(r["latency_ms"] for r in neuro_successful) / len(neuro_successful)
            if neuro_successful
            else 0
        )

        fixed_total_cost = sum(r.get("cost_usd", 0) for r in fixed_successful)
        neuro_total_cost = sum(r.get("cost_usd", 0) for r in neuro_successful)

        fixed_reference_cost = sum(r.get("reference_cost_usd", 0.0) for r in fixed_successful)
        neuro_reference_cost = sum(r.get("reference_cost_usd", 0.0) for r in neuro_successful)

        fixed_total_tokens = sum(r.get("tokens_in", 0) + r.get("tokens_out", 0) for r in fixed_successful)
        neuro_total_tokens = sum(r.get("tokens_in", 0) + r.get("tokens_out", 0) for r in neuro_successful)

        fixed_total_model_calls = sum(r.get("model_calls", 0) for r in fixed_successful)
        neuro_total_model_calls = sum(r.get("model_calls", 0) for r in neuro_successful)
        neuro_total_tool_calls = sum(r.get("tool_calls", 0) for r in neuro_successful)

        neuro_avg_confidence = 0.0
        verified = [r for r in neuro_successful if r.get("verification_confidence") is not None]
        if verified:
            neuro_avg_confidence = sum(r["verification_confidence"] for r in verified) / len(verified)

        verified_checked = [r for r in neuro_successful if r.get("verification_passed") is not None]
        verification_pass_rate = (
            sum(1 for r in verified_checked if r.get("verification_passed")) / len(verified_checked)
            if verified_checked
            else 0.0
        )

        routed_with_expected = [r for r in neuro_successful if r.get("expected_route")]
        routing_accuracy = (
            sum(1 for r in routed_with_expected if self._is_route_match(r.get("expected_route"), r.get("route_type")))
            / len(routed_with_expected)
            if routed_with_expected
            else 0.0
        )

        fixed_qualities = [r["quality_score"] for r in fixed_successful if r.get("quality_score") is not None]
        neuro_qualities = [r["quality_score"] for r in neuro_successful if r.get("quality_score") is not None]
        fixed_avg_quality = sum(fixed_qualities) / len(fixed_qualities) if fixed_qualities else None
        neuro_avg_quality = sum(neuro_qualities) / len(neuro_qualities) if neuro_qualities else None

        escalated = [r for r in neuro_successful if r.get("escalation_count", 0) > 0]
        neuro_escalation_rate = len(escalated) / len(neuro_successful) if neuro_successful else 0.0

        routing_dist = {}
        for r in neuro_successful:
            route = r.get("route_type", "unknown")
            routing_dist[route] = routing_dist.get(route, 0) + 1

        categories = set(r.get("category", "unknown") for r in self._fixed)
        category_comparison = {}
        for cat in categories:
            cat_fixed = [r for r in fixed_successful if r.get("category") == cat]
            cat_neuro = [r for r in neuro_successful if r.get("category") == cat]

            category_comparison[cat] = {
                "fixed_avg_latency": sum(r["latency_ms"] for r in cat_fixed) / len(cat_fixed) if cat_fixed else 0,
                "neuro_avg_latency": sum(r["latency_ms"] for r in cat_neuro) / len(cat_neuro) if cat_neuro else 0,
                "fixed_total_cost": sum(r.get("cost_usd", 0) for r in cat_fixed),
                "neuro_total_cost": sum(r.get("cost_usd", 0) for r in cat_neuro),
                "fixed_reference_cost": sum(r.get("reference_cost_usd", 0.0) for r in cat_fixed),
                "neuro_reference_cost": sum(r.get("reference_cost_usd", 0.0) for r in cat_neuro),
                "fixed_model_calls": sum(r.get("model_calls", 0) for r in cat_fixed),
                "neuro_model_calls": sum(r.get("model_calls", 0) for r in cat_neuro),
                "count": len(cat_fixed),
            }

        return {
            "fixed_avg_latency": fixed_avg_latency,
            "neuroroute_avg_latency": neuro_avg_latency,
            "fixed_total_cost": fixed_total_cost,
            "neuroroute_total_cost": neuro_total_cost,
            "fixed_reference_cost": fixed_reference_cost,
            "neuroroute_reference_cost": neuro_reference_cost,
            "fixed_total_tokens": fixed_total_tokens,
            "neuroroute_total_tokens": neuro_total_tokens,
            "fixed_total_model_calls": fixed_total_model_calls,
            "neuroroute_total_model_calls": neuro_total_model_calls,
            "neuroroute_total_tool_calls": neuro_total_tool_calls,
            "neuroroute_avg_verification_confidence": neuro_avg_confidence,
            "neuroroute_verification_pass_rate": verification_pass_rate,
            "neuroroute_routing_accuracy": routing_accuracy,
            "neuroroute_escalation_rate": neuro_escalation_rate,
            "fixed_avg_quality": fixed_avg_quality,
            "neuroroute_avg_quality": neuro_avg_quality,
            "routing_distribution": routing_dist,
            "category_comparison": category_comparison,
            "fixed_success_rate": len(fixed_successful) / len(self._fixed) if self._fixed else 0,
            "neuro_success_rate": len(neuro_successful) / len(self._neuro) if self._neuro else 0,
        }

    def generate_comparison_charts(self) -> dict:
        metrics = self.compute_metrics()
        charts = {}

        cat_comp = metrics["category_comparison"]
        if cat_comp:
            categories = list(cat_comp.keys())
            fixed_latencies = [cat_comp[c]["fixed_avg_latency"] for c in categories]
            neuro_latencies = [cat_comp[c]["neuro_avg_latency"] for c in categories]

            fig = go.Figure()
            fig.add_trace(go.Bar(name="Fixed Pipeline", x=categories, y=fixed_latencies, marker_color="#ef4444"))
            fig.add_trace(go.Bar(name="NeuroRoute", x=categories, y=neuro_latencies, marker_color="#6366f1"))
            fig.update_layout(
                title="Average Latency by Category",
                barmode="group",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                xaxis_title="Category",
                yaxis_title="Avg Latency (ms)",
            )
            charts["latency_comparison"] = fig

            fixed_costs = [cat_comp[c]["fixed_reference_cost"] for c in categories]
            neuro_costs = [cat_comp[c]["neuro_reference_cost"] for c in categories]

            fig = go.Figure()
            fig.add_trace(go.Bar(name="Fixed Pipeline", x=categories, y=fixed_costs, marker_color="#ef4444"))
            fig.add_trace(go.Bar(name="NeuroRoute", x=categories, y=neuro_costs, marker_color="#22c55e"))
            fig.update_layout(
                title="Reference Cloud Cost by Category (USD)",
                barmode="group",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                xaxis_title="Category",
                yaxis_title="Reference Cost (USD)",
            )
            charts["cost_comparison"] = fig

            fixed_calls = [cat_comp[c]["fixed_model_calls"] for c in categories]
            neuro_calls = [cat_comp[c]["neuro_model_calls"] for c in categories]

            fig = go.Figure()
            fig.add_trace(go.Bar(name="Fixed Pipeline", x=categories, y=fixed_calls, marker_color="#ef4444"))
            fig.add_trace(go.Bar(name="NeuroRoute", x=categories, y=neuro_calls, marker_color="#3b82f6"))
            fig.update_layout(
                title="Model Calls by Category",
                barmode="group",
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
                xaxis_title="Category",
                yaxis_title="Model Calls",
            )
            charts["model_calls_comparison"] = fig

        routing_dist = metrics["routing_distribution"]
        if routing_dist:
            fig = px.pie(
                values=list(routing_dist.values()),
                names=list(routing_dist.keys()),
                title="NeuroRoute: Routing Distribution",
                color_discrete_sequence=px.colors.qualitative.Set2,
                hole=0.4,
            )
            fig.update_layout(
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                font_color="#94a3b8",
            )
            charts["routing_distribution"] = fig

        return charts

    def generate_summary_table(self) -> pd.DataFrame:
        metrics = self.compute_metrics()

        fixed_qual = (
            f"{metrics['fixed_avg_quality']:.2f}/5"
            if metrics["fixed_avg_quality"] is not None
            else "Not Scored"
        )
        neuro_qual = (
            f"{metrics['neuroroute_avg_quality']:.2f}/5"
            if metrics["neuroroute_avg_quality"] is not None
            else "Not Scored"
        )

        data = {
            "Metric": [
                "Avg Latency (ms)",
                "Actual Billed Cost (USD)",
                "Reference Cloud Cost (USD)",
                "Total Tokens",
                "Total Model Calls",
                "Total Tool Calls",
                "Success Rate",
                "Answer Quality (1-5)",
                "Routing Accuracy",
                "Verification Pass Rate",
                "Avg Verification Score",
                "Escalation Rate",
            ],
            "Fixed Pipeline": [
                f"{metrics['fixed_avg_latency']:.1f}",
                f"${metrics['fixed_total_cost']:.6f}",
                f"${metrics['fixed_reference_cost']:.6f}",
                str(metrics["fixed_total_tokens"]),
                str(metrics["fixed_total_model_calls"]),
                "0",
                f"{metrics['fixed_success_rate']:.1%}",
                fixed_qual,
                "N/A",
                "N/A",
                "N/A",
                "N/A",
            ],
            "NeuroRoute": [
                f"{metrics['neuroroute_avg_latency']:.1f}",
                f"${metrics['neuroroute_total_cost']:.6f}",
                f"${metrics['neuroroute_reference_cost']:.6f}",
                str(metrics["neuroroute_total_tokens"]),
                str(metrics["neuroroute_total_model_calls"]),
                str(metrics["neuroroute_total_tool_calls"]),
                f"{metrics['neuro_success_rate']:.1%}",
                neuro_qual,
                f"{metrics['neuroroute_routing_accuracy']:.1%}",
                f"{metrics['neuroroute_verification_pass_rate']:.1%}",
                f"{metrics['neuroroute_avg_verification_confidence']:.1%}",
                f"{metrics['neuroroute_escalation_rate']:.1%}",
            ],
        }

        return pd.DataFrame(data)

    def get_limitations_text(self) -> str:
        return (
            "Benchmark Methodology and Limitations:\n\n"
            "1. Quality Assessment: When enabled, math queries are graded deterministically against SymPy, "
            "and open-ended queries use LLM-as-a-judge (1-5 scale), which reflects model-assessed quality rather than human annotation.\n\n"
            "2. Dataset: The test dataset contains 50 queries across predefined categories. "
            "It is representative but not exhaustive of all possible query types.\n\n"
            "3. Cost Estimation: Actual billed cost reflects free-tier pricing ($0.00 where applicable). "
            "Reference Cloud Cost estimates equivalent token spend using standard commercial per-1K-token rates.\n\n"
            "4. Latency: NeuroRoute adds routing and verification overhead on verified routes, "
            "which trades extra latency on verified medium/high queries for higher reliability.\n\n"
            "5. Single Run: Results are from a single run and may vary due to API latency "
            "fluctuations, rate limiting, and model non-determinism.\n\n"
            "6. Document Queries: Document-based queries (IDs 43-46) require pre-uploaded "
            "documents to activate RAG retrieval."
        )
