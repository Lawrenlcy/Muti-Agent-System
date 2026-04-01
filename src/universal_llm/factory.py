from __future__ import annotations

from collections.abc import Callable
from importlib import import_module
from typing import Any

from langchain_core.language_models.chat_models import BaseChatModel

from .config import LLMConfig

ProviderBuilder = Callable[[LLMConfig], BaseChatModel]
_PROVIDER_BUILDERS: dict[str, ProviderBuilder] = {}


class ProviderDependencyError(RuntimeError):
    """Raised when a provider-specific integration package is missing."""


def register_provider(name: str, builder: ProviderBuilder, *, overwrite: bool = False) -> None:
    normalized = name.strip().lower().replace("-", "_")
    if not overwrite and normalized in _PROVIDER_BUILDERS:
        raise ValueError(f"provider {normalized!r} 已存在")
    _PROVIDER_BUILDERS[normalized] = builder


def get_supported_providers() -> list[str]:
    return sorted(_PROVIDER_BUILDERS.keys())


def create_chat_model(config: LLMConfig) -> BaseChatModel:
    provider = config.provider
    try:
        builder = _PROVIDER_BUILDERS[provider]
    except KeyError as exc:
        raise ValueError(
            f"不支持的 provider: {provider!r}。当前已注册: {', '.join(get_supported_providers())}"
        ) from exc
    return builder(config)


def _optional_attr(module_name: str, attr_name: str, install_hint: str):
    try:
        module = import_module(module_name)
    except ModuleNotFoundError as exc:
        raise ProviderDependencyError(
            f"缺少依赖 {module_name!r}，可执行以下命令安装: {install_hint}"
        ) from exc
    return getattr(module, attr_name)


def _sampling_kwargs(config: LLMConfig) -> dict[str, Any]:
    kwargs: dict[str, Any] = {}
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    if config.max_tokens is not None:
        kwargs["max_tokens"] = config.max_tokens
    return kwargs


def _openai_runtime_kwargs(config: LLMConfig) -> dict[str, Any]:
    kwargs = _sampling_kwargs(config)
    if config.timeout is not None:
        kwargs["timeout"] = config.timeout
    if config.max_retries is not None:
        kwargs["max_retries"] = config.max_retries
    return kwargs


def _build_openai(config: LLMConfig) -> BaseChatModel:
    ChatOpenAI = _optional_attr(
        "langchain_openai",
        "ChatOpenAI",
        'pip install -e ".[openai]"',
    )

    kwargs = {
        "model": config.model,
        **_openai_runtime_kwargs(config),
        **config.provider_options,
    }
    api_key = config.resolve_api_key("OPENAI_API_KEY")
    if api_key:
        kwargs["api_key"] = api_key
    if config.base_url:
        kwargs["base_url"] = config.base_url
    if config.organization:
        kwargs["organization"] = config.organization
    return ChatOpenAI(**kwargs)


def _build_azure_openai(config: LLMConfig) -> BaseChatModel:
    ChatOpenAI = _optional_attr(
        "langchain_openai",
        "ChatOpenAI",
        'pip install -e ".[openai]"',
    )

    if not config.base_url:
        raise ValueError(
            "azure_openai 需要配置 base_url，例如 https://<resource>.openai.azure.com/openai/v1/"
        )

    kwargs = {
        "model": config.model,  # Azure v1 API 中该字段填写 deployment name
        "base_url": config.base_url,
        **_openai_runtime_kwargs(config),
        **config.provider_options,
    }
    api_key = config.resolve_api_key("AZURE_OPENAI_API_KEY")
    if api_key:
        kwargs["api_key"] = api_key
    return ChatOpenAI(**kwargs)


def _build_openai_compatible(config: LLMConfig) -> BaseChatModel:
    ChatOpenAI = _optional_attr(
        "langchain_openai",
        "ChatOpenAI",
        'pip install -e ".[openai]"',
    )

    if not config.base_url:
        raise ValueError("openai_compatible 需要配置 base_url")

    kwargs = {
        "model": config.model,
        "base_url": config.base_url,
        **_openai_runtime_kwargs(config),
        **config.provider_options,
    }
    api_key = config.resolve_api_key(default="EMPTY")
    if api_key:
        kwargs["api_key"] = api_key
    return ChatOpenAI(**kwargs)


def _build_vllm(config: LLMConfig) -> BaseChatModel:
    ChatOpenAI = _optional_attr(
        "langchain_openai",
        "ChatOpenAI",
        'pip install -e ".[openai]"',
    )

    kwargs = {
        "model": config.model,
        "base_url": config.base_url or "http://127.0.0.1:8000/v1",
        **_openai_runtime_kwargs(config),
        **config.provider_options,
    }
    kwargs["api_key"] = config.resolve_api_key(default="EMPTY") or "EMPTY"
    return ChatOpenAI(**kwargs)


def _build_anthropic(config: LLMConfig) -> BaseChatModel:
    ChatAnthropic = _optional_attr(
        "langchain_anthropic",
        "ChatAnthropic",
        'pip install -e ".[anthropic]"',
    )

    kwargs = {
        "model": config.model,
        **_sampling_kwargs(config),
        **config.provider_options,
    }
    if config.timeout is not None:
        kwargs["timeout"] = config.timeout
    if config.max_retries is not None:
        kwargs["max_retries"] = config.max_retries
    api_key = config.resolve_api_key("ANTHROPIC_API_KEY")
    if api_key:
        kwargs["api_key"] = api_key
    return ChatAnthropic(**kwargs)


def _build_google_genai(config: LLMConfig) -> BaseChatModel:
    ChatGoogleGenerativeAI = _optional_attr(
        "langchain_google_genai",
        "ChatGoogleGenerativeAI",
        'pip install -e ".[google]"',
    )

    kwargs = {
        "model": config.model,
        **_sampling_kwargs(config),
        **config.provider_options,
    }
    api_key = config.resolve_api_key("GOOGLE_API_KEY", "GEMINI_API_KEY")
    if api_key:
        kwargs["google_api_key"] = api_key
    return ChatGoogleGenerativeAI(**kwargs)


def _build_bedrock(config: LLMConfig) -> BaseChatModel:
    ChatBedrockConverse = _optional_attr(
        "langchain_aws",
        "ChatBedrockConverse",
        'pip install -e ".[aws]"',
    )

    kwargs = {
        "model_id": config.model,
        **config.provider_options,
    }
    if config.region_name:
        kwargs["region_name"] = config.region_name
    if config.credentials_profile_name:
        kwargs["credentials_profile_name"] = config.credentials_profile_name
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    if config.max_tokens is not None:
        kwargs["max_tokens"] = config.max_tokens
    return ChatBedrockConverse(**kwargs)


def _build_ollama(config: LLMConfig) -> BaseChatModel:
    ChatOllama = _optional_attr(
        "langchain_ollama",
        "ChatOllama",
        'pip install -e ".[ollama]"',
    )

    kwargs = {
        "model": config.model,
        "base_url": config.base_url or "http://127.0.0.1:11434",
        **config.provider_options,
    }
    if config.temperature is not None:
        kwargs["temperature"] = config.temperature
    if config.max_tokens is not None:
        kwargs["num_predict"] = config.max_tokens
    return ChatOllama(**kwargs)


register_provider("openai", _build_openai)
register_provider("azure_openai", _build_azure_openai)
register_provider("openai_compatible", _build_openai_compatible)
register_provider("vllm", _build_vllm)
register_provider("anthropic", _build_anthropic)
register_provider("google_genai", _build_google_genai)
register_provider("bedrock", _build_bedrock)
register_provider("ollama", _build_ollama)
