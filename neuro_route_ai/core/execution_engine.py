import time
from datetime import datetime

from config import (
    BudgetMode,
    ExecutionResult,
    VerificationStrategy,
    ComplexityAssessment,
    ComplexityLevel,
    TaskType,
    RoutePlan,
    RouteType,
    ModelTier,
)
from core.preprocessor import InputPreprocessor
from core.complexity_analyzer import ComplexityAnalyzer
from core.routing_engine import RoutingEngine
from core.verification_engine import VerificationEngine
from core.escalation_engine import EscalationEngine
from core.budget_manager import BudgetManager
from models.registry import ModelRegistry
from tools.calculator import Calculator
from tools.code_executor import CodeExecutor
from tracking.tracer import ExecutionTracer
from tracking.cost_tracker import CostTracker
from tracking.db_manager import DatabaseManager


class ExecutionEngine:
    def __init__(
        self,
        model_registry: ModelRegistry,
        budget_manager: BudgetManager,
        db_manager: DatabaseManager,
        preprocessor: InputPreprocessor = None,
        complexity_analyzer: ComplexityAnalyzer = None,
        routing_engine: RoutingEngine = None,
        verification_engine: VerificationEngine = None,
        escalation_engine: EscalationEngine = None,
        retrieval_engine=None,
        calculator: Calculator = None,
        code_executor: CodeExecutor = None,
    ):
        self._registry = model_registry
        self._budget_manager = budget_manager
        self._db_manager = db_manager
        self._preprocessor = preprocessor or InputPreprocessor()
        self._complexity_analyzer = complexity_analyzer
        self._routing_engine = routing_engine
        self._verification_engine = verification_engine
        self._escalation_engine = escalation_engine
        self._retrieval_engine = retrieval_engine
        self._calculator = calculator or Calculator()
        self._code_executor = code_executor or CodeExecutor()
        self._cost_tracker = CostTracker()

    def execute(
        self,
        raw_query: str,
        budget_mode: BudgetMode = None,
        confidence_threshold: float = 0.5,
    ) -> ExecutionResult:
        start_time = time.time()
        tracer = ExecutionTracer()
        tracer.start_trace()

        if budget_mode:
            self._budget_manager.set_mode(budget_mode)

        effective_mode = budget_mode or self._budget_manager.mode

        if not raw_query or not raw_query.strip():
            return ExecutionResult(
                query=raw_query or "",
                response="Please provide a query.",
                budget_mode=effective_mode,
                success=False,
                error="Empty query",
            )

        try:
            with tracer.trace_operation("preprocessor", "process"):
                context = self._preprocessor.process(raw_query)

            has_documents = False
            if self._retrieval_engine:
                has_documents = self._retrieval_engine.has_documents()

            with tracer.trace_operation("complexity_analyzer", "analyze") as ctx:
                if self._complexity_analyzer:
                    if self._registry:
                        current_lw = getattr(self._complexity_analyzer, "_lightweight_model", None)
                        if current_lw is None or not getattr(current_lw.config, "is_available", False):
                            best_lw = self._registry.get_best_model_for_tier(ModelTier.LIGHTWEIGHT)
                            if best_lw is not None:
                                self._complexity_analyzer._lightweight_model = best_lw
                    assessment = self._complexity_analyzer.analyze(
                        context,
                        has_documents,
                        allow_llm_fallback=(effective_mode != BudgetMode.ECONOMY),
                    )
                    llm_resp = getattr(self._complexity_analyzer, "last_llm_response", None)
                    if llm_resp and llm_resp.success:
                        ctx["tokens_in"] = llm_resp.tokens_in
                        ctx["tokens_out"] = llm_resp.tokens_out
                        ctx["estimated_cost_usd"] = self._cost_tracker.estimate_cost(
                            llm_resp.model_id, llm_resp.tokens_in, llm_resp.tokens_out
                        )
                        ctx["details"] = {"is_model_call": True, "model_id": llm_resp.model_id}
                else:
                    assessment = ComplexityAssessment(
                        level=ComplexityLevel.MEDIUM,
                        task_type=TaskType.REASONING,
                        reasoning_steps=3,
                        needs_retrieval=context.has_document_reference and has_documents,
                        needs_math=context.has_math_expression,
                        needs_code=context.has_code_block,
                        context_sensitivity=0.5,
                        reliability_requirement=0.5,
                        explanation="Default classification",
                    )

            with tracer.trace_operation("routing_engine", "plan"):
                if self._routing_engine:
                    route_plan = self._routing_engine.plan(assessment, has_documents)
                else:
                    route_plan = RoutePlan(
                        route_type=RouteType.ADVANCED,
                        primary_model_id="gemini-flash",
                    )

            rag_context = ""
            rag_sources = []
            rag_warning = ""

            if assessment.needs_retrieval and not has_documents:
                rag_warning = "Document retrieval was requested, but no PDF documents are currently uploaded."
                tracer.record(
                    component="rag",
                    operation="retrieve_skipped",
                    latency_ms=0.0,
                    success=False,
                    error=rag_warning,
                )
            elif route_plan.use_rag and self._retrieval_engine:
                rag_start = time.time()
                try:
                    top_k = self._budget_manager.get_top_k()
                    rag_context, rag_sources = self._retrieval_engine.generate_context_with_sources(
                        context.cleaned_text, top_k=top_k
                    )
                    rag_latency = (time.time() - rag_start) * 1000.0
                    if rag_context:
                        tracer.record(
                            component="rag",
                            operation="retrieve",
                            latency_ms=rag_latency,
                            success=True,
                            details={"chunks_retrieved": len(rag_sources)},
                        )
                    else:
                        rag_warning = "No relevant sections exceeded the similarity threshold in uploaded documents."
                        tracer.record(
                            component="rag",
                            operation="retrieve",
                            latency_ms=rag_latency,
                            success=False,
                            error=rag_warning,
                        )
                except Exception as exc:
                    rag_latency = (time.time() - rag_start) * 1000.0
                    rag_warning = f"Retrieval failed: {exc}"
                    tracer.record(
                        component="rag",
                        operation="retrieve",
                        latency_ms=rag_latency,
                        success=False,
                        error=rag_warning,
                    )

            tool_results = {}
            if "calculator" in route_plan.tools and assessment.needs_math:
                calc_start = time.time()
                expression = self._calculator.extract_math_from_query(context.cleaned_text)
                if expression:
                    calc_result = self._calculator.evaluate(expression)
                    tool_results["calculator"] = calc_result
                    tracer.record(
                        component="math_tool",
                        operation="calculate",
                        latency_ms=(time.time() - calc_start) * 1000.0,
                        success=bool(calc_result.get("success")),
                        error=calc_result.get("error", ""),
                        details={"expression": expression, "result": str(calc_result.get("result"))},
                    )
                else:
                    tracer.record(
                        component="math_tool",
                        operation="extract",
                        latency_ms=(time.time() - calc_start) * 1000.0,
                        success=False,
                        error="No mathematical expression extracted",
                    )

            user_code = None
            if "code_executor" in route_plan.tools and assessment.needs_code:
                user_code = self._code_executor.extract_code_from_text(context.raw_text)
                if user_code:
                    code_start = time.time()
                    exec_result = self._code_executor.execute(user_code)
                    tool_results["code_executor"] = exec_result
                    tracer.record(
                        component="code_tool",
                        operation="execute_input_code",
                        latency_ms=(time.time() - code_start) * 1000.0,
                        success=bool(exec_result.get("success")),
                        error=exec_result.get("error", ""),
                    )

            prompt = self._build_prompt(
                context.cleaned_text,
                rag_context,
                tool_results,
                rag_warning=rag_warning,
            )

            try:
                adapter = self._registry.get_model(route_plan.primary_model_id)
            except KeyError:
                available = self._registry.get_available_models()
                if available:
                    adapter = self._registry.get_model(available[0].model_id)
                else:
                    all_ids = list(self._registry.get_all_configs().keys())
                    adapter = self._registry.get_model(all_ids[0]) if all_ids else None

            if not adapter:
                return self._build_error_result(
                    raw_query,
                    "No AI models are registered or available. Please configure an API key.",
                    tracer,
                    effective_mode,
                    assessment=assessment,
                    route_plan=route_plan,
                )

            escalation_events = []
            inf_start = time.time()
            model_response = adapter.generate(prompt)
            inf_latency = (time.time() - inf_start) * 1000.0
            if model_response.success:
                adapter.config.is_available = True
            tracer.record(
                component="model",
                operation="inference",
                latency_ms=inf_latency,
                tokens_in=model_response.tokens_in,
                tokens_out=model_response.tokens_out,
                estimated_cost_usd=adapter.estimate_cost(
                    model_response.tokens_in, model_response.tokens_out
                ),
                success=model_response.success,
                error=model_response.error,
                details={"model_id": adapter.config.model_id, "is_model_call": True},
            )

            if not model_response.success:
                last_error = model_response.error or "Model call failed"
                failed_model_id = adapter.config.model_id
                for fallback_adapter in self._registry.get_fallback_models(failed_model_id):
                    fb_start = time.time()
                    fb_response = fallback_adapter.generate(prompt)
                    fb_latency = (time.time() - fb_start) * 1000.0
                    tracer.record(
                        component="model",
                        operation="failover_inference",
                        latency_ms=fb_latency,
                        tokens_in=fb_response.tokens_in,
                        tokens_out=fb_response.tokens_out,
                        estimated_cost_usd=fallback_adapter.estimate_cost(
                            fb_response.tokens_in, fb_response.tokens_out
                        ),
                        success=fb_response.success,
                        error=fb_response.error,
                        details={"model_id": fallback_adapter.config.model_id, "is_model_call": True},
                    )
                    if fb_response.success:
                        if self._escalation_engine:
                            escalation_events.append(
                                self._escalation_engine.create_escalation_event(
                                    reason=f"Provider failover: {last_error}",
                                    from_model=failed_model_id,
                                    to_model=fallback_adapter.config.model_id,
                                    attempt=len(escalation_events) + 1,
                                )
                            )
                        adapter = fallback_adapter
                        route_plan.primary_model_id = fallback_adapter.config.model_id
                        model_response = fb_response
                        break
                    last_error = fb_response.error or last_error

            if not model_response.success:
                return self._build_error_result(
                    raw_query,
                    f"Model error: {model_response.error}",
                    tracer,
                    effective_mode,
                    assessment=assessment,
                    route_plan=route_plan,
                )

            response_text = model_response.text

            if "code_executor" in route_plan.tools and assessment.needs_code and not user_code:
                generated_code = self._code_executor.extract_code_from_text(response_text)
                if generated_code:
                    code_start = time.time()
                    exec_result = self._code_executor.execute(generated_code)
                    tool_results["code_executor"] = exec_result
                    tracer.record(
                        component="code_tool",
                        operation="verify_generated_code",
                        latency_ms=(time.time() - code_start) * 1000.0,
                        success=bool(exec_result.get("success")),
                        error=exec_result.get("error", ""),
                    )

            verification = None
            if self._verification_engine:
                v_start = time.time()
                verification = self._verification_engine.verify(
                    query=context.cleaned_text,
                    response=response_text,
                    strategy=route_plan.verification_strategy,
                    context=rag_context,
                    model_id=route_plan.primary_model_id,
                    tool_results=tool_results,
                    rag_sources=rag_sources,
                    min_confidence_threshold=confidence_threshold,
                )
                v_details = verification.details or {}
                v_tokens_in = v_details.get("tokens_in", 0)
                v_tokens_out = v_details.get("tokens_out", 0)
                v_cost = v_details.get("cost_usd", 0.0)
                v_is_model = v_tokens_in > 0 or v_tokens_out > 0 or "verifier_model" in v_details
                tracer.record(
                    component="verification",
                    operation=route_plan.verification_strategy.value,
                    latency_ms=(time.time() - v_start) * 1000.0,
                    tokens_in=v_tokens_in,
                    tokens_out=v_tokens_out,
                    estimated_cost_usd=v_cost,
                    success=verification.passed,
                    error="; ".join(verification.issues) if not verification.passed else "",
                    details={"is_model_call": v_is_model, "model_id": v_details.get("verifier_model", "")},
                )

            current_retries = 0
            current_model_id = route_plan.primary_model_id

            if self._escalation_engine:
                self._escalation_engine.reset()

            while (
                verification
                and not verification.passed
                and self._escalation_engine
                and self._escalation_engine.should_escalate(
                    verification,
                    current_retries,
                    tracer.get_total_cost(),
                    time.time() - start_time,
                )
            ):
                if self._escalation_engine.is_response_loop(current_model_id, response_text):
                    break

                escalation_target = self._escalation_engine.get_escalation_target(
                    current_model_id,
                    current_retries,
                    max_escalation_tier=route_plan.max_escalation_tier,
                )

                if not escalation_target:
                    break

                failure_reason = "; ".join(verification.issues) if verification.issues else "Verification failed"
                event = self._escalation_engine.create_escalation_event(
                    reason=failure_reason,
                    from_model=current_model_id,
                    to_model=escalation_target,
                    attempt=current_retries + 1,
                )
                escalation_events.append(event)

                current_model_id = escalation_target
                current_retries += 1

                escalated_prompt = self._build_prompt(
                    context.cleaned_text,
                    rag_context,
                    tool_results,
                    rag_warning=rag_warning,
                    escalation_feedback=failure_reason,
                )

                try:
                    esc_adapter = self._registry.get_model(escalation_target)
                    with tracer.trace_operation("model", "escalated_inference") as ctx:
                        model_response = esc_adapter.generate(escalated_prompt)
                        ctx["tokens_in"] = model_response.tokens_in
                        ctx["tokens_out"] = model_response.tokens_out
                        ctx["estimated_cost_usd"] = esc_adapter.estimate_cost(
                            model_response.tokens_in, model_response.tokens_out
                        )
                        ctx["details"] = {"model_id": esc_adapter.config.model_id, "is_model_call": True}
                        if not model_response.success:
                            raise RuntimeError(model_response.error or "Escalated inference failed")
                except Exception:
                    break

                response_text = model_response.text

                if "code_executor" in route_plan.tools and assessment.needs_code and not user_code:
                    generated_code = self._code_executor.extract_code_from_text(response_text)
                    if generated_code:
                        code_start = time.time()
                        exec_result = self._code_executor.execute(generated_code)
                        tool_results["code_executor"] = exec_result
                        tracer.record(
                            component="code_tool",
                            operation="verify_escalated_code",
                            latency_ms=(time.time() - code_start) * 1000.0,
                            success=bool(exec_result.get("success")),
                            error=exec_result.get("error", ""),
                        )

                v_start = time.time()
                verification = self._verification_engine.verify(
                    query=context.cleaned_text,
                    response=response_text,
                    strategy=route_plan.verification_strategy,
                    context=rag_context,
                    model_id=current_model_id,
                    tool_results=tool_results,
                    rag_sources=rag_sources,
                    min_confidence_threshold=confidence_threshold,
                )
                v_details = verification.details or {}
                v_tokens_in = v_details.get("tokens_in", 0)
                v_tokens_out = v_details.get("tokens_out", 0)
                v_cost = v_details.get("cost_usd", 0.0)
                v_is_model = v_tokens_in > 0 or v_tokens_out > 0 or "verifier_model" in v_details
                tracer.record(
                    component="verification",
                    operation="re_verify",
                    latency_ms=(time.time() - v_start) * 1000.0,
                    tokens_in=v_tokens_in,
                    tokens_out=v_tokens_out,
                    estimated_cost_usd=v_cost,
                    success=verification.passed,
                    error="; ".join(verification.issues) if not verification.passed else "",
                    details={"is_model_call": v_is_model, "model_id": v_details.get("verifier_model", "")},
                )

            if rag_warning and response_text:
                response_text = f"⚠️ *{rag_warning}*\n\n{response_text}"

            total_latency = (time.time() - start_time) * 1000
            total_cost = tracer.get_total_cost()
            tokens_in, tokens_out = tracer.get_total_tokens()
            cost_source = "estimated" if total_cost > 0 else "free_tier"

            result = ExecutionResult(
                query=raw_query,
                response=response_text,
                complexity=assessment,
                route_plan=route_plan,
                verification=verification,
                escalation_events=escalation_events,
                trace=tracer.get_trace(),
                total_latency_ms=total_latency,
                total_cost_usd=total_cost,
                total_model_calls=tracer.get_total_model_calls(),
                total_tool_calls=tracer.get_total_tool_calls(),
                budget_mode=effective_mode,
                timestamp=datetime.now(),
                success=True,
                cost_source=cost_source,
                total_tokens_in=tokens_in,
                total_tokens_out=tokens_out,
                sources=rag_sources,
            )

            try:
                self._db_manager.save_execution(result)
            except Exception:
                pass

            return result

        except Exception as e:
            return self._build_error_result(
                raw_query,
                str(e),
                tracer,
                effective_mode,
                assessment=locals().get("assessment"),
                route_plan=locals().get("route_plan"),
            )

    def _build_prompt(
        self,
        query: str,
        context: str = "",
        tool_results: dict = None,
        rag_warning: str = "",
        escalation_feedback: str = "",
    ) -> str:
        parts = []

        if context:
            parts.append(f"Use the following retrieved document context to answer the question and cite source numbers when relevant:\n\n{context}\n")
        elif rag_warning:
            parts.append(f"Note: {rag_warning} Do not invent document contents.\n")

        if tool_results:
            parts.append("Tool results:")
            for tool_name, result in tool_results.items():
                if tool_name == "calculator" and isinstance(result, dict):
                    if result.get("success"):
                        parts.append(f"  Calculator ({result.get('expression', '')}) = {result.get('result', 'N/A')}")
                        if result.get("steps"):
                            parts.append(f"  Steps: {result.get('steps')}")
                elif tool_name == "code_executor" and isinstance(result, dict):
                    parts.append(f"  Code execution success: {result.get('success')}")
                    if result.get("stdout"):
                        parts.append(f"  Code output: {result.get('stdout', '')}")
                    if result.get("stderr"):
                        parts.append(f"  Code errors: {result.get('stderr', '')}")
            parts.append("")

        if escalation_feedback:
            parts.append(f"Previous attempt failed verification due to: {escalation_feedback}")
            parts.append("Correct those issues and provide a precise, verified answer.\n")

        parts.append(f"Question: {query}")
        parts.append("\nProvide a clear, accurate, and helpful response.")

        return "\n".join(parts)

    def _build_error_result(
        self, query, error, tracer, budget_mode, assessment=None, route_plan=None
    ) -> ExecutionResult:
        tokens_in, tokens_out = tracer.get_total_tokens()
        return ExecutionResult(
            query=query,
            response=f"An error occurred: {error}",
            complexity=assessment,
            route_plan=route_plan,
            trace=tracer.get_trace(),
            total_latency_ms=tracer.get_total_latency(),
            total_cost_usd=tracer.get_total_cost(),
            total_model_calls=tracer.get_total_model_calls(),
            total_tool_calls=tracer.get_total_tool_calls(),
            budget_mode=budget_mode,
            success=False,
            error=error,
            total_tokens_in=tokens_in,
            total_tokens_out=tokens_out,
        )
