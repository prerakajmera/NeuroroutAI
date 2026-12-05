import time
from contextlib import contextmanager
from datetime import datetime

from config import TraceEntry


class ExecutionTracer:
    def __init__(self):
        self._trace: list[TraceEntry] = []

    def start_trace(self):
        self._trace = []

    def record(
        self,
        component: str,
        operation: str,
        latency_ms: float,
        tokens_in: int = 0,
        tokens_out: int = 0,
        estimated_cost_usd: float = 0.0,
        success: bool = True,
        error: str = "",
        details: dict = None,
    ) -> TraceEntry:
        entry = TraceEntry(
            timestamp=datetime.now(),
            component=component,
            operation=operation,
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            estimated_cost_usd=estimated_cost_usd,
            success=success,
            error=error,
            details=details if details is not None else {},
        )
        self._trace.append(entry)
        return entry

    @contextmanager
    def trace_operation(self, component: str, operation: str):
        start_time = time.time()
        context = {"tokens_in": 0, "tokens_out": 0, "estimated_cost_usd": 0.0, "details": {}}
        try:
            yield context
            elapsed_ms = (time.time() - start_time) * 1000
            self.record(
                component=component,
                operation=operation,
                latency_ms=elapsed_ms,
                tokens_in=context.get("tokens_in", 0),
                tokens_out=context.get("tokens_out", 0),
                estimated_cost_usd=context.get("estimated_cost_usd", 0.0),
                success=True,
                details=context.get("details", {}),
            )
        except Exception as exc:
            elapsed_ms = (time.time() - start_time) * 1000
            self.record(
                component=component,
                operation=operation,
                latency_ms=elapsed_ms,
                tokens_in=context.get("tokens_in", 0),
                tokens_out=context.get("tokens_out", 0),
                estimated_cost_usd=context.get("estimated_cost_usd", 0.0),
                success=False,
                error=str(exc),
                details=context.get("details", {}),
            )
            raise

    def get_trace(self) -> list[TraceEntry]:
        return list(self._trace)

    def get_total_latency(self) -> float:
        return sum(entry.latency_ms for entry in self._trace)

    def get_total_cost(self) -> float:
        return sum(entry.estimated_cost_usd for entry in self._trace)

    def get_total_tokens(self) -> tuple[int, int]:
        tokens_in = sum(entry.tokens_in for entry in self._trace)
        tokens_out = sum(entry.tokens_out for entry in self._trace)
        return tokens_in, tokens_out

    def get_total_model_calls(self) -> int:
        return sum(
            1
            for entry in self._trace
            if entry.component in ("model", "llm", "inference")
            or bool(entry.details.get("is_model_call"))
        )

    def get_total_tool_calls(self) -> int:
        return sum(
            1 for entry in self._trace if entry.component in ("tool", "math_tool", "code_tool", "rag")
        )

    def to_dict(self) -> list[dict]:
        return [
            {
                "timestamp": entry.timestamp.isoformat(),
                "component": entry.component,
                "operation": entry.operation,
                "latency_ms": entry.latency_ms,
                "tokens_in": entry.tokens_in,
                "tokens_out": entry.tokens_out,
                "estimated_cost_usd": entry.estimated_cost_usd,
                "success": entry.success,
                "error": entry.error,
                "details": entry.details,
            }
            for entry in self._trace
        ]
