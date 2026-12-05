import json
from pathlib import Path
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from benchmark.evaluator import BenchmarkEvaluator
from benchmark.fixed_pipeline import FixedPipeline
from benchmark.runner import BenchmarkRunner
from config import ModelTier
from ui.components import render_header


def render_analytics(db_manager, execution_engine=None, model_registry=None):
    render_header("Analytics", "Detailed performance analysis, cost insights, and benchmarks")

    summary = db_manager.get_analytics_summary()

    tab1, tab2, tab3, tab4, tab5 = st.tabs([
        "📊 Performance",
        "💰 Cost",
        "🔀 Routing",
        "✅ Quality",
        "🏁 Benchmark (Fixed vs Dynamic)",
    ])

    chart_layout = dict(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font_color="#94a3b8",
        height=350,
        margin=dict(t=30, b=40, l=60, r=20),
    )

    with tab1:
        if summary["total_queries"] == 0:
            st.info("No query data yet. Run queries in the AI Playground or run the Benchmark tab.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Latency Distribution")
                latency_data = db_manager.get_latency_history(limit=200)
                if latency_data:
                    df = pd.DataFrame(latency_data).sort_values("id", ascending=True)
                    fig = px.histogram(
                        df, x="total_latency_ms", nbins=20,
                        color_discrete_sequence=["#6366f1"],
                        labels={"total_latency_ms": "Latency (ms)"},
                    )
                    fig.update_layout(**chart_layout)
                    st.plotly_chart(fig, width="stretch")

            with col2:
                st.subheader("Latency Trend")
                if latency_data:
                    df = pd.DataFrame(latency_data).sort_values("id", ascending=True)
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=list(range(1, len(df) + 1)),
                        y=df["total_latency_ms"],
                        mode="lines+markers",
                        line=dict(color="#6366f1", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(99,102,241,0.1)",
                    ))
                    fig.update_layout(**chart_layout, xaxis_title="Query #", yaxis_title="Latency (ms)")
                    st.plotly_chart(fig, width="stretch")

            model_stats = db_manager.get_model_usage_stats()
            if model_stats:
                col3, col4 = st.columns(2)

                with col3:
                    st.subheader("Avg Latency by Model")
                    models = list(model_stats.keys())
                    latencies = [model_stats[m]["avg_latency"] for m in models]
                    fig = px.bar(
                        x=models, y=latencies,
                        color_discrete_sequence=["#818cf8"],
                        labels={"x": "Model", "y": "Avg Latency (ms)"},
                    )
                    fig.update_layout(**chart_layout)
                    st.plotly_chart(fig, width="stretch")

                with col4:
                    st.subheader("Avg Latency by Route")
                    executions = db_manager.get_executions(limit=500)
                    if executions:
                        df = pd.DataFrame(executions)
                        if "route_type" in df.columns and "total_latency_ms" in df.columns:
                            route_latency = df.groupby("route_type")["total_latency_ms"].mean().reset_index()
                            fig = px.bar(
                                route_latency, x="route_type", y="total_latency_ms",
                                color_discrete_sequence=["#22c55e"],
                                labels={"route_type": "Route", "total_latency_ms": "Avg Latency (ms)"},
                            )
                            fig.update_layout(**chart_layout)
                            st.plotly_chart(fig, width="stretch")

    with tab2:
        if summary["total_queries"] == 0:
            st.info("No cost data yet. Run queries in the AI Playground first.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Cost Distribution (Estimated)")
                cost_data = db_manager.get_cost_history(limit=200)
                if cost_data:
                    df = pd.DataFrame(cost_data).sort_values("id", ascending=True)
                    fig = px.histogram(
                        df, x="total_cost_usd", nbins=20,
                        color_discrete_sequence=["#f59e0b"],
                        labels={"total_cost_usd": "Cost (USD)"},
                    )
                    fig.update_layout(**chart_layout)
                    st.plotly_chart(fig, width="stretch")

            with col2:
                st.subheader("Cumulative Cost")
                if cost_data:
                    df = pd.DataFrame(cost_data).sort_values("id", ascending=True).reset_index(drop=True)
                    df["cumulative_cost"] = df["total_cost_usd"].cumsum()
                    fig = go.Figure()
                    fig.add_trace(go.Scatter(
                        x=list(range(1, len(df) + 1)),
                        y=df["cumulative_cost"],
                        mode="lines",
                        line=dict(color="#f59e0b", width=2),
                        fill="tozeroy",
                        fillcolor="rgba(245,158,11,0.1)",
                    ))
                    fig.update_layout(**chart_layout, xaxis_title="Query #", yaxis_title="Cumulative Cost (USD)")
                    st.plotly_chart(fig, width="stretch")

            model_stats = db_manager.get_model_usage_stats()
            if model_stats:
                col3, col4 = st.columns(2)

                with col3:
                    st.subheader("Cost by Model")
                    models = list(model_stats.keys())
                    costs = [model_stats[m]["total_cost"] for m in models]
                    fig = px.bar(
                        x=models, y=costs,
                        color_discrete_sequence=["#f59e0b"],
                        labels={"x": "Model", "y": "Total Cost (USD)"},
                    )
                    fig.update_layout(**chart_layout)
                    st.plotly_chart(fig, width="stretch")

                with col4:
                    st.subheader("Cost by Route")
                    executions = db_manager.get_executions(limit=500)
                    if executions:
                        df = pd.DataFrame(executions)
                        if "route_type" in df.columns and "total_cost_usd" in df.columns:
                            route_cost = df.groupby("route_type")["total_cost_usd"].sum().reset_index()
                            fig = px.bar(
                                route_cost, x="route_type", y="total_cost_usd",
                                color_discrete_sequence=["#ef4444"],
                                labels={"route_type": "Route", "total_cost_usd": "Total Cost (USD)"},
                            )
                            fig.update_layout(**chart_layout)
                            st.plotly_chart(fig, width="stretch")

    with tab3:
        if summary["total_queries"] == 0:
            st.info("No routing data yet. Run queries in the AI Playground first.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Route Type Distribution")
                route_data = summary["route_distribution"]
                if route_data:
                    fig = px.pie(
                        values=list(route_data.values()),
                        names=list(route_data.keys()),
                        color_discrete_sequence=px.colors.qualitative.Set2,
                        hole=0.4,
                    )
                    fig.update_layout(**chart_layout)
                    st.plotly_chart(fig, width="stretch")
                else:
                    st.caption("No route data")

            with col2:
                st.subheader("Complexity Distribution")
                complexity_data = summary["complexity_distribution"]
                if complexity_data:
                    color_map = {"low": "#22c55e", "medium": "#3b82f6", "high": "#f59e0b", "critical": "#ef4444"}
                    fig = px.pie(
                        values=list(complexity_data.values()),
                        names=list(complexity_data.keys()),
                        color=list(complexity_data.keys()),
                        color_discrete_map=color_map,
                        hole=0.4,
                    )
                    fig.update_layout(**chart_layout)
                    st.plotly_chart(fig, width="stretch")
                else:
                    st.caption("No complexity data")

            st.subheader("Route Selection by Complexity")
            executions = db_manager.get_executions(limit=500)
            if executions:
                df = pd.DataFrame(executions)
                if "complexity_level" in df.columns and "route_type" in df.columns:
                    cross = pd.crosstab(df["complexity_level"], df["route_type"])
                    fig = px.bar(
                        cross, barmode="group",
                        color_discrete_sequence=px.colors.qualitative.Set2,
                    )
                    fig.update_layout(**{**chart_layout, "height": 400}, xaxis_title="Complexity", yaxis_title="Count")
                    st.plotly_chart(fig, width="stretch")

            st.subheader("Budget Mode Usage")
            if executions:
                df = pd.DataFrame(executions)
                if "budget_mode" in df.columns:
                    budget_counts = df["budget_mode"].value_counts()
                    fig = px.pie(
                        values=budget_counts.values,
                        names=budget_counts.index,
                        color_discrete_sequence=["#22c55e", "#6366f1", "#f59e0b"],
                        hole=0.4,
                    )
                    fig.update_layout(**chart_layout)
                    st.plotly_chart(fig, width="stretch")

    with tab4:
        if summary["total_queries"] == 0:
            st.info("No verification data yet. Run queries in the AI Playground first.")
        else:
            col1, col2 = st.columns(2)

            with col1:
                st.subheader("Verification Results")
                executions = db_manager.get_executions(limit=500)
                if executions:
                    df = pd.DataFrame(executions)
                    verified = df[df["verification_passed"].notna()]
                    if not verified.empty:
                        pass_count = int((verified["verification_passed"] == 1).sum())
                        fail_count = int((verified["verification_passed"] == 0).sum())
                        fig = px.pie(
                            values=[pass_count, fail_count],
                            names=["Passed", "Failed"],
                            color_discrete_map={"Passed": "#22c55e", "Failed": "#ef4444"},
                            hole=0.4,
                        )
                        fig.update_layout(**chart_layout)
                        st.plotly_chart(fig, width="stretch")
                    else:
                        st.caption("No verification data yet")

            with col2:
                st.subheader("Verification Score Distribution")
                if executions:
                    df = pd.DataFrame(executions)
                    confidence_data = df[df["verification_confidence"].notna()]
                    if not confidence_data.empty:
                        fig = px.histogram(
                            confidence_data, x="verification_confidence", nbins=20,
                            color_discrete_sequence=["#22c55e"],
                            labels={"verification_confidence": "Verification Score"},
                        )
                        fig.update_layout(**chart_layout)
                        st.plotly_chart(fig, width="stretch")
                    else:
                        st.caption("No confidence data yet")

            st.subheader("Escalation Statistics")
            col_e1, col_e2 = st.columns(2)
            with col_e1:
                st.metric("Total Escalations", summary["escalation_count"])
            with col_e2:
                escalation_rate = summary["escalation_count"] / summary["total_queries"]
                st.metric("Escalation Rate", f"{escalation_rate:.1%}")

    with tab5:
        _render_benchmark_tab(db_manager, execution_engine, model_registry)


def _render_benchmark_tab(db_manager, execution_engine, model_registry):
    st.subheader("Fixed Pipeline vs NeuroRoute Dynamic Routing")

    dataset_path = Path(__file__).resolve().parent.parent / "benchmark" / "test_dataset.json"
    dataset = []
    if dataset_path.exists():
        with open(dataset_path, "r", encoding="utf-8") as f:
            dataset = json.load(f)

    st.caption(f"Benchmark Dataset: {len(dataset)} categorized queries across factual, math, coding, reasoning, analytical, creative, document, and edge cases.")

    if dataset:
        with st.expander("Preview Test Dataset Distribution"):
            cat_counts = pd.Series([q.get("category", "unknown") for q in dataset]).value_counts().reset_index()
            cat_counts.columns = ["Category", "Query Count"]
            st.dataframe(cat_counts, width="stretch", hide_index=True)

    available_models = model_registry.get_available_models() if model_registry else []

    if execution_engine and model_registry and available_models:
        col_b1, col_b2, col_b3 = st.columns(3)
        with col_b1:
            baseline_model_id = st.selectbox(
                "Fixed Pipeline Baseline Model",
                options=[m.model_id for m in available_models],
                key="benchmark_baseline_model",
            )
        with col_b2:
            query_range = st.slider(
                "Query Range (Index)",
                min_value=0,
                max_value=len(dataset),
                value=(0, min(10, len(dataset))),
                key="benchmark_range",
            )
        with col_b3:
            delay_seconds = st.number_input(
                "API Rate-Limit Delay (s)",
                min_value=0.0,
                max_value=10.0,
                value=1.0,
                step=0.5,
                key="benchmark_delay",
            )

        score_quality = st.checkbox(
            "Score Answer Quality (SymPy for math + LLM-as-Judge for text)",
            value=True,
            key="benchmark_score_quality",
        )

        if st.button("▶️ Run Live Benchmark", key="run_live_benchmark"):
            start_idx, end_idx = query_range
            if end_idx <= start_idx:
                st.warning("Select a valid query range with end > start.")
            else:
                progress_bar = st.progress(0)
                status_text = st.empty()

                def on_progress(completed, total, item):
                    progress_bar.progress(completed / max(1, total))
                    status_text.caption(f"Completed {completed}/{total}: {item.get('category', '')} (#{item.get('id', '')})")

                baseline_adapter = model_registry.get_model(baseline_model_id)
                judge_adapter = (
                    model_registry.get_best_model_for_tier(ModelTier.VERIFICATION)
                    or model_registry.get_best_model_for_tier(ModelTier.ADVANCED)
                    or baseline_adapter
                )
                fixed_pipeline = FixedPipeline(baseline_adapter)
                runner = BenchmarkRunner(
                    execution_engine,
                    fixed_pipeline,
                    str(dataset_path),
                    judge_adapter=judge_adapter if score_quality else None,
                )
                results = runner.run_partial(
                    start_idx,
                    end_idx,
                    delay_seconds=delay_seconds,
                    progress_callback=on_progress,
                    score_quality=score_quality,
                )
                evaluator = BenchmarkEvaluator(results)
                summary_metrics = evaluator.compute_metrics()
                db_manager.save_benchmark_run(
                    dataset_size=results["dataset_size"],
                    fixed_model=baseline_model_id,
                    summary=summary_metrics,
                    results=results,
                )
                st.session_state["latest_benchmark_results"] = results
                st.success("Benchmark completed and persisted to SQLite!")
    else:
        st.warning("No live LLM API keys are currently available. Configure API keys in `.env` to execute live benchmarks.")

    saved_runs = db_manager.get_benchmark_runs(limit=10)
    results_to_show = st.session_state.get("latest_benchmark_results")

    if saved_runs:
        run_options = {
            f"Run #{r['id']} ({r['dataset_size']} queries, baseline: {r['fixed_model']}, {r['timestamp'][:19]})": r["id"]
            for r in saved_runs
        }
        selected_run_label = st.selectbox(
            "Saved Benchmark Runs",
            options=list(run_options.keys()),
            key="selected_benchmark_run",
        )
        run_record = db_manager.get_benchmark_run_by_id(run_options[selected_run_label])
        if run_record:
            results_to_show = run_record.get("results")

    if results_to_show:
        evaluator = BenchmarkEvaluator(results_to_show)
        st.markdown("### 📊 Comparison Summary")
        summary_df = evaluator.generate_summary_table()
        st.dataframe(summary_df, width="stretch", hide_index=True)

        charts = evaluator.generate_comparison_charts()
        chart_items = list(charts.values())
        for i in range(0, len(chart_items), 2):
            c_left, c_right = st.columns(2)
            with c_left:
                st.plotly_chart(chart_items[i], width="stretch")
            if i + 1 < len(chart_items):
                with c_right:
                    st.plotly_chart(chart_items[i + 1], width="stretch")

        with st.expander("Methodology & Limitations"):
            st.text(evaluator.get_limitations_text())
    else:
        st.info("No saved benchmark runs yet. Run a live benchmark above once API keys are configured.")
