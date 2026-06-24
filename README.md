# 多工具智能助手 Agent

基于 **LangChain + DeepSeek + FastAPI** 构建的多工具智能对话系统，集成天气查询、网页搜索、数学计算、知识库检索和日期时间五大工具。

## 功能特性

- **智能对话**：基于 DeepSeek-V3 大模型，理解自然语言并自动选择合适的工具
- **五大工具**：天气查询 | 网页搜索 | 数学计算 | 知识库检索 | 日期时间
- **多轮对话**：基于 `ConversationBufferWindowMemory`，保留最近 5 轮对话上下文
- **流式输出**：SSE（Server-Sent Events）实时推送，逐 token 展示回复
- **降级策略**：每个工具都有失败降级方案，不因单个工具异常而崩溃
- **Docker 部署**：多阶段构建，开箱即用

## 架构图

```mermaid
flowchart LR
    User[用户] -->|HTTP POST| FastAPI[FastAPI 服务]
    FastAPI -->|/chat| Agent[Agent Executor]
    FastAPI -->|/chat/stream| Agent
    Agent --> LLM[DeepSeek-V3 LLM]
    Agent --> Memory[对话记忆 最近5轮]
    Agent --> T1[天气查询]
    Agent --> T2[网页搜索]
    Agent --> T3[数学计算]
    Agent --> T4[知识库检索]
    Agent --> T5[日期时间]
    T1 -.->|降级| Mock[模拟数据]
    T2 -.->|降级| ErrMsg[友好提示]
    LLM --> Agent
    Agent --> FastAPI
    FastAPI -->|SSE/JSON| User
```

## 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，填入你的 DeepSeek API Key
# DEEPSEEK_API_KEY=sk-your-key-here
```

> 获取 DeepSeek API Key：[platform.deepseek.com](https://platform.deepseek.com/)

### 3. 启动服务

```bash
python -m app.main
# 或
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

服务启动后访问：http://localhost:8000
交互式 API 文档：http://localhost:8000/docs

### 4. 测试接口

**非流式对话：**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "北京今天天气怎么样？"}'
```

**流式对话：**
```bash
curl -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "3乘以7加5等于多少？"}' \
  --no-buffer
```

## API 文档

### `GET /` — 健康检查

响应：
```json
{"status": "healthy", "model": "deepseek-chat", "tools": 5}
```

### `POST /chat` — 普通对话

请求：
```json
{
  "message": "北京今天天气怎么样？",
  "session_id": "optional-session-id"
}
```

响应：
```json
{
  "reply": "北京今天晴转多云，温度 22°C...",
  "session_id": "optional-session-id"
}
```

### `POST /chat/stream` — 流式对话（SSE）

请求同上。响应为事件流：

```
data: {"type": "token", "content": "北京"}
data: {"type": "token", "content": "今天"}
data: {"type": "tool_start", "tool": "weather_query", "input": "..."}
data: {"type": "tool_end", "tool": "weather_query"}
data: {"type": "done"}
```

## 可用工具

| 工具名称 | 功能 | 降级策略 |
|----------|------|----------|
| `datetime_query` | 当前时间、时区转换、星期几、日期差 | 返回系统时间 |
| `weather_query` | 城市天气查询（OpenWeatherMap） | 返回模拟数据 |
| `web_search` | 网页搜索（DuckDuckGo） | 返回友好提示 |
| `calculator` | 表达式求值、化简、解方程、展开（sympy） | 返回错误说明 |
| `knowledge_search` | 本地知识库关键词/标题/全文检索 | 返回无结果提示 |

## 项目结构

```
multi-tool-agent/
├── app/
│   ├── __init__.py          # 包初始化
│   ├── config.py            # 配置管理（.env 读取）
│   ├── utils.py             # 公共工具（日志、格式化）
│   ├── agent.py             # Agent 核心（LLM + 工具 + 记忆 + 流式）
│   ├── main.py              # FastAPI 入口（/chat + /chat/stream）
│   └── tools/
│       ├── __init__.py      # 工具导出
│       ├── datetime_tool.py # 日期时间查询
│       ├── weather.py       # 天气查询
│       ├── search.py        # 网页搜索
│       ├── calculator.py    # 数学计算
│       ├── knowledge.py     # 知识库检索
│       └── knowledge_base.json  # 知识库数据
├── examples/                # 示例脚本
│   ├── example_1_weather.py
│   ├── example_2_search.py
│   ├── example_3_math.py
│   ├── example_4_multi.py
│   └── example_5_stream.py
├── .env.example             # 环境变量模板
├── .gitignore
├── requirements.txt
├── Dockerfile               # 多阶段构建
├── docker-compose.yml       # 一键部署
└── README.md
```

## Docker 部署

```bash
# 构建并启动
docker-compose up -d

# 查看日志
docker-compose logs -f

# 停止
docker-compose down
```

## 示例脚本

运行示例（需先配置 .env）：

```bash
python examples/example_1_weather.py   # 天气查询
python examples/example_2_search.py    # 网页搜索
python examples/example_3_math.py      # 数学计算
python examples/example_4_multi.py     # 多工具联合
python examples/example_5_stream.py    # 流式输出（需先启动服务）
```

## 技术栈

| 组件 | 技术 |
|------|------|
| LLM 框架 | LangChain >= 0.3 |
| 大模型 | DeepSeek-V3（`deepseek-chat`） |
| Web 框架 | FastAPI |
| 数学引擎 | sympy |
| 搜索引擎 | DuckDuckGo |
| 配置管理 | python-dotenv |
| 容器化 | Docker + Docker Compose |
