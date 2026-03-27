from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from typing import Any

from langchain_core.messages import BaseMessage, BaseMessageChunk

from .config import LLMConfig
from .factory import create_chat_model
from .messages import MessageInput, normalize_messages


def _content_to_text(message: BaseMessage) -> str:
    content = message.content
    if isinstance(content, str):
        return content

    if isinstance(content, list):
        chunks: list[str] = []
        for item in content:
            if isinstance(item, str):
                chunks.append(item)
            elif isinstance(item, dict):
                text = item.get("text")
                if text:
                    chunks.append(str(text))
                else:
                    chunks.append(json.dumps(item, ensure_ascii=False))
            else:
                chunks.append(str(item))
        return "\n".join(chunks)

    return str(content)


class UniversalLLMClient:
    """Thin wrapper around LangChain chat models.

    当前只处理普通消息调用，不对接 tool calling。
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.model = create_chat_model(config)

    @classmethod
    def from_config(cls, config: LLMConfig | dict[str, Any]) -> "UniversalLLMClient":
        if isinstance(config, dict):
            config = LLMConfig.model_validate(config)
        return cls(config)

    def _bind_runtime_kwargs(self, **runtime_kwargs: Any):
        merged = {**self.config.default_invoke_kwargs, **runtime_kwargs}
        if merged:
            return self.model.bind(**merged)
        return self.model

    def invoke(self, payload: MessageInput, **runtime_kwargs: Any) -> BaseMessage:
        runnable = self._bind_runtime_kwargs(**runtime_kwargs)
        messages = normalize_messages(payload, system_prompt=self.config.system_prompt)
        return runnable.invoke(messages)

    async def ainvoke(self, payload: MessageInput, **runtime_kwargs: Any) -> BaseMessage:
        runnable = self._bind_runtime_kwargs(**runtime_kwargs)
        messages = normalize_messages(payload, system_prompt=self.config.system_prompt)
        return await runnable.ainvoke(messages)

    def invoke_text(self, payload: MessageInput, **runtime_kwargs: Any) -> str:
        return _content_to_text(self.invoke(payload, **runtime_kwargs))

    async def ainvoke_text(self, payload: MessageInput, **runtime_kwargs: Any) -> str:
        response = await self.ainvoke(payload, **runtime_kwargs)
        return _content_to_text(response)

    def stream(self, payload: MessageInput, **runtime_kwargs: Any) -> Iterator[BaseMessageChunk]:
        runnable = self._bind_runtime_kwargs(**runtime_kwargs)
        messages = normalize_messages(payload, system_prompt=self.config.system_prompt)
        yield from runnable.stream(messages)

    async def astream(self, payload: MessageInput, **runtime_kwargs: Any) -> AsyncIterator[BaseMessageChunk]:
        runnable = self._bind_runtime_kwargs(**runtime_kwargs)
        messages = normalize_messages(payload, system_prompt=self.config.system_prompt)
        async for chunk in runnable.astream(messages):
            yield chunk

    def stream_text(self, payload: MessageInput, **runtime_kwargs: Any) -> Iterator[str]:
        for chunk in self.stream(payload, **runtime_kwargs):
            text = _content_to_text(chunk)
            if text:
                yield text

    async def astream_text(self, payload: MessageInput, **runtime_kwargs: Any) -> AsyncIterator[str]:
        async for chunk in self.astream(payload, **runtime_kwargs):
            text = _content_to_text(chunk)
            if text:
                yield text
