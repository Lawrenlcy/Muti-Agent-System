from __future__ import annotations

import os
import time
import uuid
from typing import Any

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from .client import UniversalLLMClient
from .config import LLMConfig
from .factory import ProviderDependencyError, get_supported_providers
from .teacher_agent import TeacherAgent


class ChatMessagePayload(BaseModel):
    role: str = Field(default="user")
    content: Any


class ChatRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    base_url: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: float | None = None
    max_retries: int | None = None
    organization: str | None = None
    system_prompt: str | None = None
    region_name: str | None = None
    credentials_profile_name: str | None = None
    provider_options: dict[str, Any] = Field(default_factory=dict)
    invoke_kwargs: dict[str, Any] = Field(default_factory=dict)
    messages: list[ChatMessagePayload]


class OpenAICompatChatRequest(BaseModel):
    model_config = ConfigDict(extra="allow")

    messages: list[ChatMessagePayload]
    model: str | None = None
    provider: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    base_url: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: float | None = None
    max_retries: int | None = None
    organization: str | None = None
    system_prompt: str | None = None
    region_name: str | None = None
    credentials_profile_name: str | None = None
    provider_options: dict[str, Any] | None = None
    stream: bool = False


class TeacherAskRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    question: str
    subject: str | None = None
    provider: str | None = None
    model: str | None = None
    api_key: str | None = None
    api_key_env: str | None = None
    base_url: str | None = None
    temperature: float | None = None
    max_tokens: int | None = None
    timeout: float | None = None
    max_retries: int | None = None
    organization: str | None = None
    system_prompt: str | None = None
    region_name: str | None = None
    credentials_profile_name: str | None = None
    provider_options: dict[str, Any] = Field(default_factory=dict)
    invoke_kwargs: dict[str, Any] = Field(default_factory=dict)
    search_max_results: int = 5


def _env_or_none(name: str) -> str | None:
    value = os.getenv(name)
    return value if value not in (None, "") else None


def _env_bool(name: str, default: bool = False) -> bool:
    value = _env_or_none(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _load_default_config() -> dict[str, Any]:
    data: dict[str, Any] = {}

    mapping = {
        "provider": "UNIVERSAL_LLM_PROVIDER",
        "model": "UNIVERSAL_LLM_MODEL",
        "api_key": "UNIVERSAL_LLM_API_KEY",
        "api_key_env": "UNIVERSAL_LLM_API_KEY_ENV",
        "base_url": "UNIVERSAL_LLM_BASE_URL",
        "organization": "UNIVERSAL_LLM_ORGANIZATION",
        "system_prompt": "UNIVERSAL_LLM_SYSTEM_PROMPT",
        "region_name": "UNIVERSAL_LLM_REGION_NAME",
        "credentials_profile_name": "UNIVERSAL_LLM_CREDENTIALS_PROFILE_NAME",
    }
    for key, env_name in mapping.items():
        value = _env_or_none(env_name)
        if value is not None:
            data[key] = value

    float_mapping = {
        "temperature": "UNIVERSAL_LLM_TEMPERATURE",
        "timeout": "UNIVERSAL_LLM_TIMEOUT",
    }
    for key, env_name in float_mapping.items():
        value = _env_or_none(env_name)
        if value is not None:
            data[key] = float(value)

    int_mapping = {
        "max_tokens": "UNIVERSAL_LLM_MAX_TOKENS",
        "max_retries": "UNIVERSAL_LLM_MAX_RETRIES",
    }
    for key, env_name in int_mapping.items():
        value = _env_or_none(env_name)
        if value is not None:
            data[key] = int(value)

    data["streaming"] = _env_bool("UNIVERSAL_LLM_STREAMING", default=False)
    return data


def _build_config(payload: dict[str, Any]) -> LLMConfig:
    merged = _load_default_config()
    merged.update({k: v for k, v in payload.items() if v is not None})

    if not merged.get("provider"):
        raise HTTPException(status_code=400, detail="缺少 provider，或未配置 UNIVERSAL_LLM_PROVIDER")
    if not merged.get("model"):
        raise HTTPException(status_code=400, detail="缺少 model，或未配置 UNIVERSAL_LLM_MODEL")

    try:
        return LLMConfig.model_validate(merged)
    except Exception as exc:  # pragma: no cover - HTTP error wrapping
        raise HTTPException(status_code=400, detail=f"配置校验失败: {exc}") from exc


def _chat_completion_response(model: str, text: str) -> dict[str, Any]:
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": text,
                },
                "finish_reason": "stop",
            }
        ],
        "usage": None,
    }


app = FastAPI(title="Universal LLM API", version="0.2.0")


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "name": "Universal LLM API",
        "version": "0.2.0",
        "docs": "/docs",
        "supported_providers": get_supported_providers(),
        "features": ["chat", "tool-calling", "teacher-agent"],
    }


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/providers")
def providers() -> dict[str, list[str]]:
    return {"providers": get_supported_providers()}


@app.post("/chat")
def chat(request: ChatRequest) -> dict[str, Any]:
    config = _build_config(request.model_dump(exclude={"messages", "invoke_kwargs"}, exclude_none=True))

    try:
        client = UniversalLLMClient.from_config(config)
        text = client.invoke_text([message.model_dump() for message in request.messages], **request.invoke_kwargs)
    except ProviderDependencyError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"调用失败: {exc}") from exc

    return {
        "provider": config.provider,
        "model": config.model,
        "text": text,
    }


@app.post("/teacher/ask")
def teacher_ask(request: TeacherAskRequest) -> dict[str, Any]:
    config = _build_config(
        request.model_dump(
            exclude={
                "question",
                "subject",
                "invoke_kwargs",
                "search_max_results",
            },
            exclude_none=True,
        )
    )

    try:
        agent = TeacherAgent(
            config,
            search_max_results=request.search_max_results,
        )
        result = agent.ask(request.question, subject=request.subject, **request.invoke_kwargs)
    except ProviderDependencyError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"教师 Agent 调用失败: {exc}") from exc

    return {
        "provider": config.provider,
        "model": config.model,
        "subject": request.subject,
        "search_query": result.search_query,
        "materials": result.materials,
        "answer": result.answer,
        "sources": result.sources,
    }


@app.post("/v1/chat/completions")
def openai_compatible_chat(request: OpenAICompatChatRequest) -> dict[str, Any]:
    if request.stream:
        raise HTTPException(status_code=400, detail="当前服务层暂未实现 HTTP streaming，建议使用 stream=false")

    payload = request.model_dump(exclude={"messages", "stream"}, exclude_none=True)
    payload["provider_options"] = payload.get("provider_options") or {}

    config = _build_config(payload)

    invoke_kwargs: dict[str, Any] = {}
    extra_fields = request.model_extra or {}
    passthrough_keys = {
        "top_p",
        "frequency_penalty",
        "presence_penalty",
        "stop",
        "seed",
        "extra_body",
        "response_format",
    }
    for key in passthrough_keys:
        if key in extra_fields:
            invoke_kwargs[key] = extra_fields[key]

    try:
        client = UniversalLLMClient.from_config(config)
        text = client.invoke_text([message.model_dump() for message in request.messages], **invoke_kwargs)
    except ProviderDependencyError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"调用失败: {exc}") from exc

    return _chat_completion_response(config.model, text)
