from typing import Dict, List, Optional

from config import ModelConfig, ModelTier, MODEL_CONFIGS, reload_env
from models.base_model import BaseModelAdapter
from models.groq_adapter import GroqAdapter
from models.gemini_adapter import GeminiAdapter
from models.openai_adapter import OpenAIAdapter


PROVIDER_ADAPTER_MAP = {
    "groq": GroqAdapter,
    "gemini": GeminiAdapter,
    "openai": OpenAIAdapter,
}


class ModelRegistry:
    _instance: Optional["ModelRegistry"] = None

    def __init__(self, model_configs: Dict[str, ModelConfig]):
        self._configs = dict(model_configs)
        self._adapters: Dict[str, BaseModelAdapter] = {}
        for model_id, config in self._configs.items():
            self._register_adapter(model_id, config)

    def _register_adapter(self, model_id: str, config: ModelConfig) -> None:
        adapter_class = PROVIDER_ADAPTER_MAP.get(config.provider)
        if adapter_class:
            self._adapters[model_id] = adapter_class(config)

    def register_model(self, config: ModelConfig, adapter: Optional[BaseModelAdapter] = None) -> None:
        self._configs[config.model_id] = config
        if adapter is not None:
            self._adapters[config.model_id] = adapter
        else:
            self._register_adapter(config.model_id, config)

    def get_model(self, model_id: str) -> BaseModelAdapter:
        if model_id not in self._adapters:
            raise KeyError(f"Model '{model_id}' not found in registry")
        return self._adapters[model_id]

    def get_all_configs(self) -> Dict[str, ModelConfig]:
        return dict(self._configs)

    def get_models_by_tier(self, tier: ModelTier) -> List[BaseModelAdapter]:
        return [
            adapter
            for model_id, adapter in self._adapters.items()
            if self._configs[model_id].tier == tier
        ]

    def get_available_models(self) -> List[ModelConfig]:
        return [
            config
            for config in self._configs.values()
            if config.is_available
        ]

    def is_any_model_available(self) -> bool:
        return len(self.get_available_models()) > 0

    def check_availability(self, reload_from_env: bool = False) -> None:
        if reload_from_env:
            reload_env()
        for model_id, adapter in self._adapters.items():
            if reload_from_env and hasattr(adapter, "refresh_client"):
                adapter.refresh_client()
            self._configs[model_id].is_available = adapter.health_check()

    def get_best_model_for_tier(self, tier: ModelTier) -> Optional[BaseModelAdapter]:
        for model_id, adapter in self._adapters.items():
            if self._configs[model_id].tier == tier and self._configs[model_id].is_available:
                return adapter
        return None

    def get_fallback_models(self, exclude_model_id: str) -> List[BaseModelAdapter]:
        excluded_cfg = self._configs.get(exclude_model_id)
        excluded_provider = excluded_cfg.provider if excluded_cfg else None
        tier_priority = [ModelTier.ADVANCED, ModelTier.VERIFICATION, ModelTier.LIGHTWEIGHT]
        cross_provider = []
        same_provider = []
        for tier in tier_priority:
            for model_id, adapter in self._adapters.items():
                cfg = self._configs[model_id]
                if model_id != exclude_model_id and cfg.tier == tier and cfg.is_available:
                    if excluded_provider and cfg.provider != excluded_provider:
                        cross_provider.append(adapter)
                    else:
                        same_provider.append(adapter)
        return cross_provider + same_provider

    @classmethod
    def get_global_registry(cls) -> "ModelRegistry":
        if cls._instance is None:
            cls._instance = ModelRegistry(MODEL_CONFIGS)
        return cls._instance
