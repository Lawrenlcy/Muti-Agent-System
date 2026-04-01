import os

from universal_llm import LLMConfig, UniversalLLMClient


def multiply(a: int, b: int) -> str:
    """把两个整数相乘，并返回计算结果。"""
    return str(a * b)


config = LLMConfig(
    provider=os.getenv("DEMO_PROVIDER", "openai_compatible"),
    model=os.getenv("DEMO_MODEL", "qwen-max"),
    base_url=os.getenv("DEMO_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    api_key="env:YOUR_API_KEY",
    temperature=0,
)

client = UniversalLLMClient.from_config(config)
result = client.invoke_with_tools(
    "请计算 17 * 29，只能通过工具来完成计算，再把结果告诉我。",
    [multiply],
    max_iterations=4,
)

print("回答：")
print(result.final_message.content)
print("\n工具过程中收集到的来源：", result.sources)
