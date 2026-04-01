import os

from universal_llm import LLMConfig, TeacherAgent


config = LLMConfig(
    provider=os.getenv("DEMO_PROVIDER", "openai_compatible"),
    model=os.getenv("DEMO_MODEL", "qwen-max"),
    base_url=os.getenv("DEMO_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    api_key="env:YOUR_API_KEY",
    temperature=0.2,
)

agent = TeacherAgent(config, search_max_results=5)
result = agent.ask(
    "数学二模",
    subject="高中数学",
)

print("=== 检索 Query ===")
print(result.search_query)
print("\n=== 教师 Agent 回答 ===")
print(result.answer)
