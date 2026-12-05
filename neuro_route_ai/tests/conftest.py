import sys
from pathlib import Path

ROOT_DIR = str(Path(__file__).resolve().parent.parent)
if ROOT_DIR not in sys.path:
    sys.path.insert(0, ROOT_DIR)

from config import ModelConfig, ModelResponse, ModelTier
from models.base_model import BaseModelAdapter


class StubModelAdapter(BaseModelAdapter):
    def __init__(
        self,
        model_id: str,
        tier: ModelTier,
        provider: str = "stub",
        available: bool = True,
        responses: list[ModelResponse] = None,
        cost_in: float = 0.0,
        cost_out: float = 0.0,
    ):
        config = ModelConfig(
            model_id=model_id,
            provider=provider,
            model_name=f"{model_id}-v1",
            tier=tier,
            capabilities=["general", "reasoning"],
            cost_per_1k_input_tokens=cost_in,
            cost_per_1k_output_tokens=cost_out,
            is_available=available,
        )
        super().__init__(config)
        self._responses = list(responses) if responses else []
        self.calls: list[str] = []

    def generate(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.7) -> ModelResponse:
        self.calls.append(prompt)
        if self._responses:
            return self._responses.pop(0)
        return ModelResponse(
            text=f"Stub response from {self.config.model_id}",
            model_id=self.config.model_id,
            tokens_in=20,
            tokens_out=30,
            latency_ms=15.0,
            success=True,
        )

    def health_check(self) -> bool:
        return self.config.is_available
