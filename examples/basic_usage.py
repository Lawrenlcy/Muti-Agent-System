import os

from universal_llm import LLMConfig, UniversalLLMClient


# OpenAI-compatible 供应商可按以下方式接入：
#   - OpenAI: provider="openai"
#   - Azure OpenAI: provider="azure_openai"
#   - 本地 vLLM: provider="vllm"
#   - 其它兼容 OpenAI 协议的供应商: provider="openai_compatible"
#
# 运行前配置以下环境变量：
#   export YOUR_API_KEY=xxxx
#
# 如果使用通义千问兼容模式，可保留下面的默认值；
# 如果使用其他供应商，请按实际 endpoint / model 修改。
config = LLMConfig(
    provider=os.getenv("DEMO_PROVIDER", "openai_compatible"),
    model=os.getenv("DEMO_MODEL", "qwen-max"),
    base_url=os.getenv("DEMO_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1"),
    api_key="env:YOUR_API_KEY",
    temperature=0.2,
    system_prompt="你是一个专业、简洁的中文助手。",
)

client = UniversalLLMClient.from_config(config)
response = client.invoke_text("请用一句话介绍 LangChain。")
print(response)
