from abc import ABC, abstractmethod

from config import ModelConfig, ModelResponse


class BaseModelAdapter(ABC):
    def __init__(self, config: ModelConfig):
        self.config = config

    @abstractmethod
    def generate(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.7) -> ModelResponse:
        pass

    def health_check(self) -> bool:
        try:
            response = self.generate("ping", max_tokens=10, temperature=0.0)
            return response.success
        except Exception:
            return False

    def estimate_cost(self, tokens_in: int, tokens_out: int) -> float:
        input_cost = (tokens_in / 1000.0) * self.config.cost_per_1k_input_tokens
        output_cost = (tokens_out / 1000.0) * self.config.cost_per_1k_output_tokens
        return input_cost + output_cost
