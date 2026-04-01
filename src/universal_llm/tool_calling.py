from __future__ import annotations

import json
import re
import uuid
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, TypeAlias

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.tools import BaseTool, StructuredTool

ToolLike: TypeAlias = BaseTool | Callable[..., Any]

_URL_PATTERN = re.compile(r"https?://[^\s<>'\"]+")


@dataclass
class ToolLoopResult:
    final_message: BaseMessage
    messages: list[BaseMessage]
    sources: list[str] = field(default_factory=list)


def coerce_tool(tool_like: ToolLike) -> BaseTool:
    if isinstance(tool_like, BaseTool):
        return tool_like
    if callable(tool_like):
        return StructuredTool.from_function(tool_like)
    raise TypeError(f"无法转换为 LangChain Tool: {type(tool_like)!r}")


def coerce_tools(tools: Sequence[ToolLike]) -> list[BaseTool]:
    return [coerce_tool(tool_like) for tool_like in tools]


def stringify_tool_output(value: Any) -> str:
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, indent=2, default=str)


def _collect_urls(value: Any, seen: set[str], ordered: list[str]) -> None:
    if isinstance(value, dict):
        for item in value.values():
            _collect_urls(item, seen, ordered)
        return

    if isinstance(value, (list, tuple, set)):
        for item in value:
            _collect_urls(item, seen, ordered)
        return

    if isinstance(value, str):
        for matched in _URL_PATTERN.findall(value):
            cleaned = matched.rstrip('.,);]')
            if cleaned not in seen:
                seen.add(cleaned)
                ordered.append(cleaned)


def extract_urls(value: Any) -> list[str]:
    ordered: list[str] = []
    _collect_urls(value, set(), ordered)
    return ordered


def run_bound_tool_loop(
    runnable: Any,
    messages: Sequence[BaseMessage],
    tools: Sequence[BaseTool],
    *,
    max_iterations: int = 8,
) -> ToolLoopResult:
    if max_iterations < 1:
        raise ValueError("max_iterations 必须大于等于 1")

    history = list(messages)
    tool_map = {tool.name: tool for tool in tools}
    sources: list[str] = []
    seen_sources: set[str] = set()

    for _ in range(max_iterations):
        ai_message = runnable.invoke(history)
        history.append(ai_message)

        tool_calls = getattr(ai_message, "tool_calls", None) or []
        if not tool_calls:
            return ToolLoopResult(final_message=ai_message, messages=history, sources=sources)

        for tool_call in tool_calls:
            tool_name = str(tool_call.get("name", "")).strip()
            tool_args = tool_call.get("args", {}) or {}
            tool_call_id = str(tool_call.get("id") or f"toolcall_{uuid.uuid4().hex}")
            tool = tool_map.get(tool_name)

            if tool is None:
                history.append(
                    ToolMessage(
                        content=f"工具 {tool_name!r} 不存在。",
                        tool_call_id=tool_call_id,
                        name=tool_name or None,
                        status="error",
                    )
                )
                continue

            try:
                artifact = tool.invoke(tool_args)
                content = stringify_tool_output(artifact)
                status = "success"
            except Exception as exc:  # pragma: no cover - defensive runtime path
                artifact = {"tool": tool_name, "error": str(exc)}
                content = f"工具 {tool_name!r} 执行失败: {exc}"
                status = "error"

            for url in extract_urls(artifact):
                if url not in seen_sources:
                    seen_sources.add(url)
                    sources.append(url)

            history.append(
                ToolMessage(
                    content=content,
                    artifact=artifact,
                    tool_call_id=tool_call_id,
                    name=tool_name,
                    status=status,
                )
            )

    raise RuntimeError(f"工具调用轮数超过上限 {max_iterations}，可能出现循环调用")
