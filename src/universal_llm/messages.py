from __future__ import annotations

from collections.abc import Sequence
from typing import Any, TypeAlias

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

MessageItem: TypeAlias = (
    str
    | BaseMessage
    | tuple[str, Any]
    | dict[str, Any]
)
MessageInput: TypeAlias = MessageItem | Sequence[MessageItem]


_ROLE_TO_MESSAGE = {
    "system": SystemMessage,
    "user": HumanMessage,
    "human": HumanMessage,
    "assistant": AIMessage,
    "ai": AIMessage,
}


def _to_message(item: MessageItem) -> BaseMessage:
    if isinstance(item, BaseMessage):
        return item

    if isinstance(item, str):
        return HumanMessage(content=item)

    if isinstance(item, tuple):
        if len(item) != 2:
            raise ValueError("tuple message 必须是 (role, content) 格式")
        role, content = item
        message_cls = _ROLE_TO_MESSAGE.get(role.strip().lower())
        if message_cls is None:
            raise ValueError(f"不支持的消息角色: {role}")
        return message_cls(content=content)

    if isinstance(item, dict):
        role = str(item.get("role", "user")).strip().lower()
        content = item.get("content", "")
        message_cls = _ROLE_TO_MESSAGE.get(role)
        if message_cls is None:
            raise ValueError(f"不支持的消息角色: {role}")
        return message_cls(content=content)

    raise TypeError(f"无法识别的消息类型: {type(item)!r}")


def normalize_messages(payload: MessageInput, system_prompt: str | None = None) -> list[BaseMessage]:
    if isinstance(payload, (str, BaseMessage, tuple, dict)):
        messages = [_to_message(payload)]
    else:
        messages = [_to_message(item) for item in payload]

    if system_prompt and not any(isinstance(message, SystemMessage) for message in messages):
        messages.insert(0, SystemMessage(content=system_prompt))

    return messages
