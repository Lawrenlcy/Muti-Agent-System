from universal_llm import LLMConfig, UniversalLLMClient


# 任何 OpenAI-compatible 供应商都可以这样接入：
#   - OpenAI: provider="openai"
#   - Azure OpenAI: provider="azure_openai"
#   - 本地 vLLM: provider="vllm"
#   - 其它兼容 OpenAI 协议的供应商: provider="openai_compatible"
# 以阿里云百炼平台为例
config = LLMConfig(
    provider="openai_compatible",
    model="qwen3-next-80b-a3b-instruct",
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
    api_key="sk-已隐去",
    temperature=0.2,
    system_prompt="你是一个专业、简洁的中文助手。",
)

client = UniversalLLMClient.from_config(config)
response = client.invoke_text("请用一句话介绍 LangChain。")
print(response)
