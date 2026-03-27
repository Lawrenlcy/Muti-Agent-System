from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field, field_validator


class LLMConfig(BaseModel):
    """Unified configuration for multiple LangChain chat providers.

    Notes:
    - `provider` is intentionally a string so custom providers registered at runtime
      can be used without changing this model.
    - For providers that expose an OpenAI-compatible endpoint, prefer
      `openai_compatible` or `vllm`.
    """

    provider: str
    model: str
    api_key: str | None = None
    api_key_env: str | None = None
    base_url: str | None = None
    temperature: float | None = 0.0
    max_tokens: int | None = None
    timeout: float | None = 60.0
    max_retries: int = 2
    streaming: bool = False
    organization: str | None = None
    system_prompt: str | None = None
    region_name: str | None = None
    credentials_profile_name: str | None = None
    default_invoke_kwargs: dict[str, Any] = Field(default_factory=dict)
    provider_options: dict[str, Any] = Field(default_factory=dict)

    @field_validator("provider")
    @classmethod
    def normalize_provider(cls, value: str) -> str:
        value = value.strip().lower().replace("-", "_")
        if not value:
            raise ValueError("provider 不能为空")
        return value

    @field_validator("model")
    @classmethod
    def validate_model(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("model 不能为空")
        return value

    @field_validator("temperature")
    @classmethod
    def validate_temperature(cls, value: float | None) -> float | None:
        if value is None:
            return None
        if not 0 <= value <= 2:
            raise ValueError("temperature 必须在 0 到 2 之间")
        return value

    @classmethod
    def from_json(cls, path: str | Path) -> "LLMConfig":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls.model_validate(data)

    def resolve_api_key(self, *default_env_names: str, default: str | None = None) -> str | None:
        if self.api_key:
            if self.api_key.startswith("env:"):
                return os.getenv(self.api_key[4:], default)
            return self.api_key

        if self.api_key_env:
            return os.getenv(self.api_key_env, default)

        for env_name in default_env_names:
            if env_name and os.getenv(env_name):
                return os.getenv(env_name)

        return default
