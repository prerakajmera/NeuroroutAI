import time

import config as app_config
from config import ModelConfig, ModelResponse, OPENAI_API_KEY, QUERY_TIMEOUT_SECONDS
from models.base_model import BaseModelAdapter


class OpenAIAdapter(BaseModelAdapter):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.client = None
        self._call_count = 0
        self._init_client(OPENAI_API_KEY)

    def _init_client(self, api_key: str) -> None:
        self.client = None
        if api_key:
            try:
                from openai import OpenAI
                self.client = OpenAI(api_key=api_key, timeout=QUERY_TIMEOUT_SECONDS)
            except Exception:
                self.client = None

    def refresh_client(self) -> None:
        self._init_client(app_config.get_api_key("openai"))

    def generate(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.7) -> ModelResponse:
        if not self.client:
            return ModelResponse(
                text="",
                model_id=self.config.model_id,
                success=False,
                error="OpenAI API key not configured",
            )
        try:
            start_time = time.time()
            response = self.client.chat.completions.create(
                model=self.config.model_name,
                messages=[{"role": "user", "content": prompt}],
                max_tokens=max_tokens,
                temperature=temperature,
            )
            latency_ms = (time.time() - start_time) * 1000.0

            tokens_in = response.usage.prompt_tokens if response.usage else 0
            tokens_out = response.usage.completion_tokens if response.usage else 0
            text = response.choices[0].message.content if response.choices else ""

            self._call_count += 1
            if self._call_count == 1:
                self.config.avg_latency_ms = latency_ms
            else:
                self.config.avg_latency_ms = (
                    self.config.avg_latency_ms * (self._call_count - 1) + latency_ms
                ) / self._call_count

            return ModelResponse(
                text=text or "",
                model_id=self.config.model_id,
                tokens_in=tokens_in,
                tokens_out=tokens_out,
                latency_ms=latency_ms,
                success=True,
            )
        except Exception as e:
            return ModelResponse(
                text="",
                model_id=self.config.model_id,
                success=False,
                error=str(e),
            )

    def health_check(self) -> bool:
        if not self.client:
            return False
        try:
            response = self.generate("ping", max_tokens=10, temperature=0.0)
            return response.success
        except Exception:
            return False
