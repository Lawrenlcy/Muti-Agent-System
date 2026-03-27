from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="EMPTY")

resp = client.chat.completions.create(
    model="qwen3-next-80b-a3b-instruct",
    messages=[
        {"role": "system", "content": "你是一个中文助手。"},
        {"role": "user", "content": "请用一句话介绍 vLLM。"},
    ],
)

print(resp.choices[0].message.content)
