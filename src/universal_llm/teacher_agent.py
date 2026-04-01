from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage

from .client import UniversalLLMClient
from .config import LLMConfig
from .messages import message_to_text
from .research_tools import build_teacher_tools

DEFAULT_TEACHER_SYSTEM_PROMPT = """
你是一名耐心、严谨、懂考试资料检索与教学组织的教师 Agent。

工作原则：
1. 资料来源以“学科网搜索结果”作为依据。
2. 先根据学生问题在学科网检索相关资料，再依据“资料名称、所属专辑、标签、发布时间”等信息组织回答。
3. 不编造资料正文内容；如未获得资料正文，仅可基于检索到的资料标题和元信息进行归纳。
4. 回答需使用中文，语言适合学生或教师快速理解。
5. 若问题属于资料检索类请求，应总结这些资料适用的年级、场景与使用方式。
6. 若问题属于知识点问答，可结合检索到的资料名称与通识知识进行解释，并明确说明答案基于学科网检索结果整理。
""".strip()


@dataclass
class TeacherAgentResult:
    answer: str
    sources: list[str]
    messages: list[BaseMessage]
    materials: list[dict[str, Any]]
    subject: str | None = None
    search_query: str | None = None
    raw_answer: str | None = None


class TeacherAgent:
    def __init__(
        self,
        config: LLMConfig | dict[str, Any],
        *,
        search_max_results: int = 5,
        system_prompt: str | None = None,
    ):
        self.client = UniversalLLMClient.from_config(config)
        self.search_max_results = search_max_results
        self.tools = build_teacher_tools(default_search_results=search_max_results)
        self.search_tool = self.tools[0]
        base_system_prompt = system_prompt or DEFAULT_TEACHER_SYSTEM_PROMPT
        if self.client.config.system_prompt:
            self.system_prompt = f"{self.client.config.system_prompt}\n\n{base_system_prompt}"
        else:
            self.system_prompt = base_system_prompt

    def _build_search_query(self, question: str, subject: str | None = None) -> str:
        question = question.strip()
        subject = (subject or "").strip()
        if not subject:
            return question
        if subject in question:
            return question
        return f"{subject} {question}"

    def _format_material_line(self, material: dict[str, Any], index: int) -> str:
        title = material.get("resource_name") or material.get("title") or "未命名资料"
        extras: list[str] = []
        if material.get("album_name"):
            extras.append(f"专辑：{material['album_name']}")
        if material.get("tags"):
            extras.append("标签：" + " / ".join(material["tags"][:6]))
        if material.get("publish_time"):
            extras.append(f"时间：{material['publish_time']}")
        suffix = f"（{'；'.join(extras)}）" if extras else ""
        return f"{index}. {title}{suffix}"

    def _format_answer(
        self,
        *,
        narrative: str,
        materials: list[dict[str, Any]],
        sources: list[str],
    ) -> str:
        sections: list[str] = []

        if materials:
            material_lines = [self._format_material_line(material, idx) for idx, material in enumerate(materials, start=1)]
            sections.append("学科网检索到的资料：\n" + "\n".join(material_lines))

        sections.append("教师整理回答：\n" + (narrative.strip() or "已完成学科网检索，但未生成可用于组织回答的有效文本。"))

        if sources:
            source_lines = [f"- {url}" for url in sources]
            sections.append("资料链接：\n" + "\n".join(source_lines))

        return "\n\n".join(sections)

    def ask(
        self,
        question: str,
        *,
        subject: str | None = None,
        max_results: int | None = None,
        **runtime_kwargs: Any,
    ) -> TeacherAgentResult:
        question = question.strip()
        if not question:
            raise ValueError("question 不能为空")

        search_query = self._build_search_query(question, subject=subject)
        search_payload = self.search_tool.invoke({"query": search_query, "max_results": max_results or self.search_max_results})
        materials = search_payload.get("results", [])
        sources = [material.get("resource_url") for material in materials if material.get("resource_url")]

        material_context = {
            "query": search_payload.get("query"),
            "search_url": search_payload.get("search_url"),
            "total_count": search_payload.get("total_count"),
            "results": materials,
        }

        prompt = (
            f"学生问题：{question}\n"
            f"学科：{subject or '未指定'}\n"
            f"你已经从学科网检索到了相关资料，请基于下面这些资料名称和元信息来组织回答。\n"
            "要求：\n"
            "1. 先概括检索结果反映出的资料类型与适用场景；\n"
            "2. 再针对学生问题给出简洁、准确、适合教学的回答；\n"
            "3. 如问题属于资料检索类请求，请重点说明这些资料的使用方式；\n"
            "4. 不编造资料正文中的具体内容；\n"
            "5. 不重复输出“资料链接”小节，该部分由外层统一拼接。\n\n"
            f"学科网检索结果(JSON)：\n{json.dumps(material_context, ensure_ascii=False, indent=2)}"
        )

        messages: list[BaseMessage] = [SystemMessage(content=self.system_prompt), HumanMessage(content=prompt)]
        final_message = self.client.invoke(messages, **runtime_kwargs)
        messages.append(final_message)
        raw_answer = message_to_text(final_message)
        answer = self._format_answer(narrative=raw_answer, materials=materials, sources=sources)

        return TeacherAgentResult(
            answer=answer,
            sources=sources,
            messages=messages,
            materials=materials,
            subject=subject,
            search_query=search_query,
            raw_answer=raw_answer,
        )

    def run(self, question: str, *, subject: str | None = None, **runtime_kwargs: Any) -> str:
        return self.ask(question, subject=subject, **runtime_kwargs).answer
