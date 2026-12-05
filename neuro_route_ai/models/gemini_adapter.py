import time

import config as app_config
from config import ModelConfig, ModelResponse, GEMINI_API_KEY, QUERY_TIMEOUT_SECONDS
from models.base_model import BaseModelAdapter


class GeminiAdapter(BaseModelAdapter):
    def __init__(self, config: ModelConfig):
        super().__init__(config)
        self.client = None
        self._legacy_model = None
        self._sdk_mode = None
        self._call_count = 0
        self._init_client(GEMINI_API_KEY)

    def _init_client(self, api_key: str) -> None:
        self.client = None
        self._legacy_model = None
        self._sdk_mode = None
        if api_key:
            try:
                from google import genai
                from google.genai import types
                self._types = types
                self.client = genai.Client(
                    api_key=api_key,
                    http_options=types.HttpOptions(timeout=QUERY_TIMEOUT_SECONDS * 1000),
                )
                self._sdk_mode = "google_genai"
            except Exception:
                try:
                    import google.generativeai as legacy_genai
                    legacy_genai.configure(api_key=api_key)
                    self._legacy_genai = legacy_genai
                    self._legacy_model = legacy_genai.GenerativeModel(self.config.model_name)
                    self._sdk_mode = "legacy"
                except Exception:
                    self._sdk_mode = None

    def refresh_client(self) -> None:
        self._init_client(app_config.get_api_key("gemini"))

    def generate(self, prompt: str, max_tokens: int = 2048, temperature: float = 0.7) -> ModelResponse:
        if not self._sdk_mode:
            return ModelResponse(
                text="",
                model_id=self.config.model_id,
                success=False,
                error="Gemini API key not configured",
            )
        try:
            start_time = time.time()
            tokens_in = 0
            tokens_out = 0
            text = ""

            if self._sdk_mode == "google_genai":
                gen_config = self._types.GenerateContentConfig(
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                )
                response = self.client.models.generate_content(
                    model=self.config.model_name,
                    contents=prompt,
                    config=gen_config,
                )
                text = getattr(response, "text", "") or ""
                usage = getattr(response, "usage_metadata", None)
                if usage:
                    tokens_in = getattr(usage, "prompt_token_count", 0) or 0
                    tokens_out = getattr(usage, "candidates_token_count", 0) or 0
            else:
                generation_config = self._legacy_genai.types.GenerationConfig(
                    max_output_tokens=max_tokens,
                    temperature=temperature,
                )
                response = self._legacy_model.generate_content(
                    prompt,
                    generation_config=generation_config,
                )
                text = response.text if hasattr(response, "text") else ""
                if hasattr(response, "usage_metadata") and response.usage_metadata:
                    tokens_in = getattr(response.usage_metadata, "prompt_token_count", 0) or 0
                    tokens_out = getattr(response.usage_metadata, "candidates_token_count", 0) or 0

            latency_ms = (time.time() - start_time) * 1000.0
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
        if not self._sdk_mode:
            return False
        for attempt in range(2):
            try:
                response = self.generate("Reply with OK.", max_tokens=128, temperature=0.0)
                if response.success:
                    return True
                err_lower = (response.error or "").lower()
                if attempt == 0 and any(tok in err_lower for tok in ("503", "unavailable", "timeout", "temporarily", "connection")):
                    time.sleep(0.4)
                    continue
                return False
            except Exception:
                if attempt == 0:
                    time.sleep(0.4)
                    continue
                return False
        return False
