"""Universal LangChain-based LLM client."""

from .client import UniversalLLMClient
from .config import LLMConfig
from .factory import create_chat_model, get_supported_providers, register_provider
from .research_tools import build_teacher_tools, build_zxxk_search_url, search_zxxk_resources
from .teacher_agent import TeacherAgent, TeacherAgentResult
from .tool_calling import ToolLoopResult

__all__ = [
    "LLMConfig",
    "UniversalLLMClient",
    "ToolLoopResult",
    "TeacherAgent",
    "TeacherAgentResult",
    "search_zxxk_resources",
    "build_zxxk_search_url",
    "build_teacher_tools",
    "create_chat_model",
    "get_supported_providers",
    "register_provider",
]
