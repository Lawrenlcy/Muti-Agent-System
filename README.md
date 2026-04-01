# 通用 LangChain LLM 接口 + Tool Calling + 学科网教师 Agent + vLLM/Qwen

本项目包含以下四部分能力：

1. **统一的 LangChain LLM 调用接口**
2. **LangChain Tool Calling 对接**
3. **一个简单的教师 Agent**：固定先到学科网搜索资料，再组织语言回答
4. **vLLM 部署本地 Qwen 1.5B 的脚本与示例**

教师 Agent 的资料检索入口采用以下学科网搜索页：

- `https://search.zxxk.com/doc/?kw=<查询词>`

例如：

- `https://search.zxxk.com/doc/?kw=数学二模`

教师 Agent 会：

1. 先拼接 `kw` 查询学科网
2. 抓取搜索结果中的**资料名称 / 专辑名称 / 标签 / 发布时间 / 链接**
3. 把这些检索结果喂给 LLM
4. 返回：
   - 搜索到的资料名称
   - 教师整理后的说明/回答
   - 资料链接

> 说明：当前版本基于学科网搜索结果的元信息进行回答，不直接读取资料正文全文。该能力更适合资料检索、资料整理与资料用途归纳，不适用于还原付费资料内部全文内容。

---

## 1. 目录结构

```text
.
├── README.md
├── pyproject.toml
├── deploy
│   └── vllm
│       ├── serve_qwen_1_5b.sh
│       └── smoke_test.py
├── examples
│   ├── basic_usage.py
│   ├── teacher_agent_cli.py
│   ├── tool_calling_demo.py
│   └── vllm_qwen_1_5b.py
└── src
    └── universal_llm
        ├── __init__.py
        ├── client.py
        ├── config.py
        ├── factory.py
        ├── messages.py
        ├── research_tools.py
        ├── server.py
        ├── teacher_agent.py
        └── tool_calling.py
```

---

## 2. 已支持的 provider

内置支持：

- `openai`
- `azure_openai`
- `anthropic`
- `google_genai`
- `bedrock`
- `ollama`
- `vllm`
- `openai_compatible`

也支持通过 `register_provider(...)` 扩展私有 provider。

---

## 3. 安装

### 3.1 基础安装

```bash
pip install -e .
```

### 3.2 安装 OpenAI / OpenAI-compatible 能力

```bash
pip install -e ".[openai]"
```

### 3.3 安装教师 Agent 依赖

```bash
pip install -e ".[openai,agent]"
```

教师 Agent 依赖：

- `httpx`
- `beautifulsoup4`

### 3.4 安装 API 服务

```bash
pip install -e ".[openai,api]"
```

### 3.5 一次安装全部主流依赖

```bash
pip install -e ".[all]"
```

---

## 4. 最基础的 LLM 调用

先设置 API Key：

```bash
export YOUR_API_KEY=API 密钥
```

再运行：

```bash
python examples/basic_usage.py
```

如需覆盖默认示例中的 endpoint / model，可设置以下环境变量：

```bash
export DEMO_PROVIDER=openai_compatible
export DEMO_BASE_URL=https://your-endpoint/v1
export DEMO_MODEL=your-model
python examples/basic_usage.py
```

---

## 5. LangChain Tool Calling

### 5.1 代码示例

```python
from universal_llm import LLMConfig, UniversalLLMClient


def multiply(a: int, b: int) -> str:
    """把两个整数相乘，并返回结果。"""
    return str(a * b)


client = UniversalLLMClient.from_config({
    "provider": "openai_compatible",
    "model": "your-model",
    "base_url": "https://your-endpoint/v1",
    "api_key": "env:YOUR_API_KEY",
})

result = client.invoke_with_tools(
    "请计算 17 * 29，只能通过工具完成计算。",
    [multiply],
    max_iterations=4,
)

print(result.final_message.content)
```

### 5.2 运行示例

```bash
export YOUR_API_KEY=API 密钥
python examples/tool_calling_demo.py
```

> 注意：Tool Calling 依赖底层模型本身支持工具调用。常见可用选择包括 OpenAI、支持工具调用的 Qwen 兼容模型、以及支持 tool calling 的其他 OpenAI-compatible 模型。

---

## 6. 学科网教师 Agent

该部分用于实现面向学科网资料检索的教师 Agent。

### 6.1 工作流程

教师 Agent 会固定执行：

1. 根据问题生成搜索词
2. 请求：`https://search.zxxk.com/doc/?kw=<搜索词>`
3. 抓取前 N 条资料
4. 提取每条资料的：
   - 资料名称
   - 资料链接
   - 所属专辑
   - 标签
   - 发布时间
5. 再让 LLM 基于这些检索结果组织语言回答

### 6.2 内置的学科网搜索工具

```python
from universal_llm import search_zxxk_resources

result = search_zxxk_resources("数学二模", max_results=5)
print(result)
```

返回结构大致如下：

```python
{
  "query": "数学二模",
  "search_url": "https://search.zxxk.com/doc/?kw=%E6%95%B0%E5%AD%A6%E4%BA%8C%E6%A8%A1",
  "total_count": 22721,
  "results": [
    {
      "resource_name": "精品解析：......数学试卷",
      "resource_url": "https://www.zxxk.com/soft/xxxxxx.html",
      "album_name": "2026届......二诊模拟考试试卷",
      "album_url": "https://www.zxxk.com/docpack/xxxxxx.html",
      "tags": ["2026", "高三", "二模", "答案", "解析"],
      "publish_time": "3月29日 发布"
    }
  ]
}
```

### 6.3 教师 Agent 代码示例

```python
from universal_llm import LLMConfig, TeacherAgent

agent = TeacherAgent(
    LLMConfig(
        provider="openai_compatible",
        model="your-model",
        base_url="https://your-endpoint/v1",
        api_key="env:YOUR_API_KEY",
        temperature=0.2,
    ),
    search_max_results=5,
)

result = agent.ask("数学二模", subject="高中数学")
print(result.answer)
```

### 6.4 运行 CLI 示例

```bash
export YOUR_API_KEY=API 密钥
python examples/teacher_agent_cli.py
```

### 6.5 教师 Agent 返回什么

`TeacherAgentResult` 里包含：

- `answer`: 已格式化的最终回答
- `materials`: 学科网搜索到的资料列表
- `sources`: 资料链接列表
- `search_query`: 实际使用的学科网查询词

### 6.6 典型回答结构

教师 Agent 最终会返回类似结构：

```text
学科网检索到的资料：
1. 资料A（专辑：...；标签：...）
2. 资料B（专辑：...；标签：...）

教师整理回答：
这些资料主要集中在高三/中考二模试卷、解析卷、校联考资料，适合用于...

资料链接：
- https://www.zxxk.com/soft/...
- https://www.zxxk.com/soft/...
```

### 6.7 适合的使用场景

适用场景：

- 找“数学二模 / 物理一轮复习 / 高三化学电解池”等资料
- 归纳某类资料适合什么年级、什么用途
- 帮老师或学生快速筛资料
- 给出基于资料名称的备考建议

不适用场景：

- 直接读取学科网资料全文
- 还原付费文档内部完整内容
- 对资料正文做精细问答

---

## 7. 启动 HTTP 服务

### 7.1 启动

```bash
pip install -e ".[openai,api]"
uvicorn universal_llm.server:app --host 0.0.0.0 --port 8080
```

### 7.2 健康检查

```bash
curl http://127.0.0.1:8080/healthz
```

### 7.3 普通聊天接口

```bash
curl http://127.0.0.1:8080/chat \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "openai_compatible",
    "model": "your-model",
    "base_url": "https://your-endpoint/v1",
    "api_key": "env:YOUR_API_KEY",
    "messages": [
      {"role": "user", "content": "请介绍一下 LangChain"}
    ]
  }'
```

### 7.4 教师 Agent 接口

```bash
curl http://127.0.0.1:8080/teacher/ask \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "openai_compatible",
    "model": "your-model",
    "base_url": "https://your-endpoint/v1",
    "api_key": "env:YOUR_API_KEY",
    "subject": "高中数学",
    "question": "数学二模"
  }'
```

返回中会包含：

- `search_query`
- `materials`
- `answer`
- `sources`

---

## 8. vLLM 部署 Qwen 1.5B

默认采用：

- 模型：`Qwen/Qwen2.5-1.5B-Instruct`
- 对外服务名：`qwen-1_5b`

### 8.1 启动 vLLM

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

### 8.2 运行本地 vLLM 示例

```bash
python examples/vllm_qwen_1_5b.py
```

> vLLM 更适合部署在 Linux + GPU 环境中；Mac 环境更适合开发与轻量验证。

---

## 9. 自定义 provider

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

## 10. 后续可继续扩展

如需继续扩展为更完整的多智能体教育系统，可进一步增加以下能力：

1. 资料二次筛选（按学段 / 学科 / 年级 / 年份）
2. 学科网结果缓存
3. 题型分析 / 试卷归类
4. 章节知识点到资料推荐的映射
5. 结合 OCR / PDF 抽取做精细问答
6. 课程规划 / 作业批改 / 讲题 Agent
7. WebSocket 流式输出

---

## 11. 参考资料

- [LangChain Tools](https://docs.langchain.com/oss/python/langchain/tools)
- [LangChain Tool Calling](https://python.langchain.com/docs/how_to/tool_calling/)
- [学科网搜索示例](https://search.zxxk.com/doc/?kw=%E6%95%B0%E5%AD%A6%E4%BA%8C%E6%A8%A1)
- [LangChain ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai)
- [vLLM OpenAI-compatible server](https://docs.vllm.ai/en/latest/serving/openai_compatible_server/)
- [Qwen2.5-1.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct)
