from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from typing import Any

from langchain_core.messages import BaseMessage, BaseMessageChunk

from .config import LLMConfig
from .factory import create_chat_model
from .messages import MessageInput, message_to_text, normalize_messages
from .tool_calling import ToolLike, ToolLoopResult, coerce_tools, run_bound_tool_loop


class UniversalLLMClient:
    """Thin wrapper around LangChain chat models.

    当前支持：
    - 普通消息调用
    - LangChain Tool Calling
    - 流式输出
    """

    def __init__(self, config: LLMConfig):
        self.config = config
        self.model = create_chat_model(config)

    @classmethod
    def from_config(cls, config: LLMConfig | dict[str, Any]) -> "UniversalLLMClient":
        if isinstance(config, dict):
            config = LLMConfig.model_validate(config)
        return cls(config)

    def _merged_runtime_kwargs(self, **runtime_kwargs: Any) -> dict[str, Any]:
        return {**self.config.default_invoke_kwargs, **runtime_kwargs}

    def _bind_runtime_kwargs(self, runnable: Any | None = None, **runtime_kwargs: Any):
        target = runnable or self.model
        merged = self._merged_runtime_kwargs(**runtime_kwargs)
        if merged:
            return target.bind(**merged)
        return target

    def invoke(self, payload: MessageInput, **runtime_kwargs: Any) -> BaseMessage:
        runnable = self._bind_runtime_kwargs(**runtime_kwargs)
        messages = normalize_messages(payload, system_prompt=self.config.system_prompt)
        return runnable.invoke(messages)

    async def ainvoke(self, payload: MessageInput, **runtime_kwargs: Any) -> BaseMessage:
        runnable = self._bind_runtime_kwargs(**runtime_kwargs)
        messages = normalize_messages(payload, system_prompt=self.config.system_prompt)
        return await runnable.ainvoke(messages)

    def invoke_text(self, payload: MessageInput, **runtime_kwargs: Any) -> str:
        return message_to_text(self.invoke(payload, **runtime_kwargs))

    async def ainvoke_text(self, payload: MessageInput, **runtime_kwargs: Any) -> str:
        response = await self.ainvoke(payload, **runtime_kwargs)
        return message_to_text(response)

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
            text = message_to_text(chunk)
            if text:
                yield text

    async def astream_text(self, payload: MessageInput, **runtime_kwargs: Any) -> AsyncIterator[str]:
        async for chunk in self.astream(payload, **runtime_kwargs):
            text = message_to_text(chunk)
            if text:
                yield text

    def bind_tools(self, tools: Sequence[ToolLike], **tool_bind_kwargs: Any):
        normalized_tools = coerce_tools(tools)
        bind_tools = getattr(self.model, "bind_tools", None)
        if bind_tools is None:
            raise NotImplementedError(
                f"当前模型不支持 tool calling: provider={self.config.provider}, model={self.config.model}"
            )

        try:
            return bind_tools(normalized_tools, **tool_bind_kwargs)
        except NotImplementedError as exc:
            raise NotImplementedError(
                f"当前模型不支持 tool calling: provider={self.config.provider}, model={self.config.model}"
            ) from exc

    def invoke_with_tools(
        self,
        payload: MessageInput,
        tools: Sequence[ToolLike],
        *,
        max_iterations: int = 8,
        tool_bind_kwargs: dict[str, Any] | None = None,
        **runtime_kwargs: Any,
    ) -> ToolLoopResult:
        normalized_tools = coerce_tools(tools)
        runnable = self.bind_tools(normalized_tools, **(tool_bind_kwargs or {}))
        runnable = self._bind_runtime_kwargs(runnable, **runtime_kwargs)
        messages = normalize_messages(payload, system_prompt=self.config.system_prompt)
        return run_bound_tool_loop(runnable, messages, normalized_tools, max_iterations=max_iterations)
