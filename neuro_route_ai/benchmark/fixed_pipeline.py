import time

from models.base_model import BaseModelAdapter
from config import ModelResponse


class FixedPipeline:
    def __init__(self, model_adapter: BaseModelAdapter):
        self._adapter = model_adapter

    def execute(self, query: str) -> dict:
        if not query or not query.strip():
            return {
                "response": "Empty query",
                "latency_ms": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "cost_usd": 0.0,
                "model_id": self._adapter.config.model_id,
                "model_calls": 0,
                "success": False,
                "error": "Empty query",
            }

        start_time = time.time()

        response = self._adapter.generate(
            f"Answer the following question:\n\n{query}",
            max_tokens=2048,
            temperature=0.7,
        )

        latency_ms = (time.time() - start_time) * 1000

        cost = self._adapter.estimate_cost(response.tokens_in, response.tokens_out)

        return {
            "response": response.text if response.success else f"Error: {response.error}",
            "latency_ms": latency_ms,
            "tokens_in": response.tokens_in,
            "tokens_out": response.tokens_out,
            "cost_usd": cost,
            "model_id": self._adapter.config.model_id,
            "model_calls": 1,
            "success": response.success,
            "error": response.error if not response.success else "",
        }
