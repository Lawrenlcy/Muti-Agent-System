from universal_llm import LLMConfig, UniversalLLMClient


config = LLMConfig(
    provider="vllm",
    model="qwen-1_5b",
    base_url="http://127.0.0.1:8000/v1",
    api_key="EMPTY",
    temperature=0.2,
    system_prompt="你是一个擅长中文问答的本地模型服务。",
)

client = UniversalLLMClient.from_config(config)

print(
    client.invoke_text(
        "请用中文介绍一下你自己，并说明你是通过 vLLM 暴露 OpenAI-compatible API 被调用的。"
    )
)
