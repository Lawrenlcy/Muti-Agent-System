# 通用 LangChain LLM 调用接口 + vLLM 部署 Qwen 1.5B

这个仓库现在提供两部分内容：

1. 一个基于 LangChain 的**通用 LLM 调用接口**。
2. 一套用 **vLLM 部署本地 Qwen 1.5B** 的脚本与调用示例。

---

## 1. 设计目标

为了尽量满足“支持所有供应商”的目标，这里采用了三层方案：

- **内置主流 provider 适配器**：
  - `openai`
  - `azure_openai`
  - `anthropic`
  - `google_genai`
  - `bedrock`
  - `ollama`
  - `vllm`
- **统一 OpenAI-compatible 接口**：
  - `openai_compatible`
  - 只要供应商暴露的是 OpenAI 兼容协议，就可以直接接入。
- **运行时扩展注册**：
  - 通过 `register_provider(...)` 可以补充私有供应商或内部平台。

也就是说，工程上“支持所有供应商”的实现方式是：

- 已内置主流官方集成；
- 兼容 OpenAI 协议的供应商零改动接入；
- 不兼容的供应商通过注册扩展接入。

---

## 2. 目录结构

```text
.
├── README.md
├── pyproject.toml
├── examples
│   ├── basic_usage.py
│   └── vllm_qwen_1_5b.py
├── deploy
│   └── vllm
│       ├── serve_qwen_1_5b.sh
│       └── smoke_test.py
└── src
    └── universal_llm
        ├── __init__.py
        ├── client.py
        ├── config.py
        ├── factory.py
        └── messages.py
```

---

## 3. 安装

### 3.1 基础安装

```bash
pip install -e .
```

### 3.2 安装全部主流 provider 依赖

```bash
pip install -e ".[all]"
```

### 3.3 如果只需要某个 provider

```bash
pip install -e ".[openai]"
pip install -e ".[anthropic]"
pip install -e ".[google]"
pip install -e ".[aws]"
pip install -e ".[ollama]"
```

---

## 4. 通用接口怎么用

### 4.1 最基础调用

```python
from universal_llm import LLMConfig, UniversalLLMClient

config = LLMConfig(
    provider="openai",
    model="your-model-name",
    api_key="env:OPENAI_API_KEY",
    temperature=0.2,
)

client = UniversalLLMClient.from_config(config)
print(client.invoke_text("你好，请介绍一下你自己。"))
```

### 4.2 OpenAI-compatible 供应商

```python
from universal_llm import LLMConfig, UniversalLLMClient

config = LLMConfig(
    provider="openai_compatible",
    model="your-model-name",
    base_url="https://your-endpoint/v1",
    api_key="env:YOUR_API_KEY",
)

client = UniversalLLMClient.from_config(config)
print(client.invoke_text("写一句欢迎词"))
```

### 4.3 本地 vLLM

```python
from universal_llm import LLMConfig, UniversalLLMClient

config = LLMConfig(
    provider="vllm",
    model="qwen-1_5b",
    base_url="http://127.0.0.1:8000/v1",
    api_key="EMPTY",
)

client = UniversalLLMClient.from_config(config)
print(client.invoke_text("请用中文介绍 LangChain。"))
```

### 4.4 传递运行时参数

`UniversalLLMClient` 支持在每次调用时传递额外参数。
这对 vLLM 很有用，比如传 `extra_body={"top_k": 40}`。

```python
resp = client.invoke_text(
    "解释一下 Transformer",
    extra_body={"top_k": 40},
)
```

---

## 5. 核心接口说明

### `LLMConfig`

统一配置对象，主要字段：

- `provider`: 供应商类型
- `model`: 模型名
- `api_key`: 直接写 key，或写成 `env:XXX`
- `api_key_env`: 单独指定环境变量名
- `base_url`: OpenAI-compatible / Azure / vLLM / Ollama 常用
- `temperature`: 采样温度
- `max_tokens`: 最大输出 token
- `timeout`: 超时时间
- `system_prompt`: 默认 system prompt
- `provider_options`: provider 初始化额外参数
- `default_invoke_kwargs`: 每次请求默认附带的生成参数

### `UniversalLLMClient`

提供统一方法：

- `invoke(...)`
- `ainvoke(...)`
- `invoke_text(...)`
- `ainvoke_text(...)`
- `stream(...)`
- `astream(...)`
- `stream_text(...)`
- `astream_text(...)`

---

## 6. 注册自定义供应商

如果某个供应商没有被内置支持，可以动态注册：

```python
from universal_llm import LLMConfig, UniversalLLMClient, register_provider

def build_my_provider(config: LLMConfig):
    from langchain_openai import ChatOpenAI
    return ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=config.resolve_api_key(default="EMPTY"),
    )

register_provider("my_provider", build_my_provider)

client = UniversalLLMClient.from_config({
    "provider": "my_provider",
    "model": "foo-model",
    "base_url": "https://example.com/v1",
    "api_key": "env:MY_PROVIDER_API_KEY",
})
```

---

## 7. 用 vLLM 部署 Qwen 1.5B

这里默认选择的是：

- **模型**：`Qwen/Qwen2.5-1.5B-Instruct`
- **对外服务名**：`qwen-1_5b`

### 7.1 环境要求

vLLM 部署建议单独放到 Linux 机器上运行。

建议环境：

- Linux
- Python 3.12（推荐）
- NVIDIA GPU（最常见）

### 7.2 安装 vLLM

推荐在部署机上新建虚拟环境后安装：

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U vllm openai
```

### 7.3 启动服务

直接执行：

```bash
bash deploy/vllm/serve_qwen_1_5b.sh
```

默认等价于：

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --served-model-name qwen-1_5b \
  --host 0.0.0.0 \
  --port 8000 \
  --api-key EMPTY \
  --dtype auto \
  --gpu-memory-utilization 0.90 \
  --max-model-len 32768
```

### 7.4 冒烟测试

```bash
python deploy/vllm/smoke_test.py
```

或者 curl：

```bash
curl http://127.0.0.1:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer EMPTY" \
  -d '{
    "model": "qwen-1_5b",
    "messages": [
      {"role": "system", "content": "你是一个中文助手。"},
      {"role": "user", "content": "请用一句话介绍 vLLM。"}
    ]
  }'
```

---

## 8. 与通用接口联动调用本地 vLLM

启动 vLLM 后，直接运行：

```bash
python examples/vllm_qwen_1_5b.py
```

或者在自己代码里这样写：

```python
from universal_llm import LLMConfig, UniversalLLMClient

client = UniversalLLMClient.from_config({
    "provider": "vllm",
    "model": "qwen-1_5b",
    "base_url": "http://127.0.0.1:8000/v1",
    "api_key": "EMPTY",
    "temperature": 0.2,
})

print(client.invoke_text("请用中文解释一下多智能体系统。"))
```
