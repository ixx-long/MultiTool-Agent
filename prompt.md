# 多工具智能助手 Agent — 项目构建指令

> **执行约束**：按文件依赖顺序逐文件生成，禁止 `...`、`同上`、`略` 等省略写法。每个文件输出完整代码。

---

## 一、技术栈（精确版本）

| 组件 | 选型 | 备注 |
|------|------|------|
| 语言 | Python 3.10+ | — |
| LLM 框架 | LangChain ≥ 0.3 | AgentExecutor + Tools |
| 模型 | DeepSeek-V3（`deepseek-chat`） | 兼容 OpenAI SDK，`base_url=https://api.deepseek.com/v1` |
| Web 框架 | FastAPI | 提供 `/chat` 和 `/chat/stream` 两个端点 |
| 流式 | `StreamingResponse` + `AsyncIterator[bytes]` | SSE 格式 |
| 数学 | sympy | — |
| 搜索 | duckduckgo-search | — |
| 配置 | python-dotenv | `.env` 管理所有 Key |
| 容器 | Docker + docker-compose | — |

---

## 二、项目结构（按生成顺序）

```
multi-tool-agent/
├── .env.example              # ① 环境变量模板
├── .gitignore                # ② Git 忽略规则
├── requirements.txt          # ③ 精确依赖（不写版本范围）
├── app/
│   ├── __init__.py
│   ├── config.py             # ④ 配置中心（pydantic-settings 或 os.getenv）
│   ├── utils.py              # ⑤ 公共工具（日志初始化、异常包装）
│   ├── tools/
│   │   ├── __init__.py       # ⑥ 导出 TOOLS 列表
│   │   ├── weather.py        # ⑦ 天气查询（OpenWeatherMap / mock 降级）
│   │   ├── search.py         # ⑧ 网页搜索（DuckDuckGo）
│   │   ├── calculator.py     # ⑨ 数学计算（sympy）
│   │   ├── knowledge.py      # ⑩ 知识库检索（本地 JSON/TXT 匹配）
│   │   └── datetime_tool.py  # ⑪ 日期时间查询
│   ├── agent.py              # ⑫ Agent 核心（工具注册、执行链、降级策略）
│   └── main.py               # ⑬ FastAPI 入口（最后生成，依赖以上所有）
├── examples/
│   ├── example_1_weather.py  # ⑭ 单工具调用示例
│   ├── example_2_search.py   # ⑮ 网页搜索示例
│   ├── example_3_math.py     # ⑯ 数学计算示例
│   ├── example_4_multi.py    # ⑰ 多工具联合调用示例
│   └── example_5_stream.py   # ⑱ 流式输出示例
├── Dockerfile                # ⑲ 容器镜像
├── docker-compose.yml        # ⑳ 一键启动
└── README.md                 # ㉑ 最后生成（项目说明 + 架构图 + API 文档 + 示例截图）
```

---

## 三、核心功能要求（逐条实现检查清单）

### 3.1 Agent 主体

- [ ] 使用 `ChatOpenAI`（指向 DeepSeek base_url，传入 `api_key` + `model="deepseek-chat"`）
- [ ] 使用 `AgentExecutor.from_agent_and_tools()` 或 `create_tool_calling_agent()` + `AgentExecutor`
- [ ] 提示词模板：中文 System Prompt，明确 Agent 身份和工具调用策略
- [ ] `ConversationBufferWindowMemory`，`k=5`（保留最近 5 轮对话），`memory_key="chat_history"`

### 3.2 五个工具（统一规范）

每个工具必须满足：

- [ ] 使用 `@tool` 装饰器 或 `StructuredTool.from_function()`
- [ ] 必须字段：`name`、`description`（中文）、`args_schema`（Pydantic BaseModel）
- [ ] 每个工具独立一个文件，内部包含 `def tool_func(args) -> str:`
- [ ] 异常时返回友好提示字符串，绝不 raise

| 工具 | 实现方案 | 降级策略 |
|------|----------|----------|
| 天气查询 | `requests` 调 OpenWeatherMap API（免费 Key） | API 不可用时返回 mock 数据 |
| 网页搜索 | `duckduckgo_search` 库 | 搜索失败返回"暂时无法搜索" |
| 数学计算 | `sympy.sympify()` 解析表达式 | 非法表达式返回"无法计算" |
| 知识库检索 | 本地 `knowledge_base.json` 文件，模糊匹配 | 无匹配返回"未找到相关内容" |
| 日期时间 | `datetime` + `pytz`，支持时区转换 | 格式错误返回当前时间 |

### 3.3 流式输出

- [ ] FastAPI 端点返回 `StreamingResponse`
- [ ] 生成器函数用 `async def`，yield SSE 格式：`data: {json}\n\n`
- [ ] 每收到一个 token 就 yield 一次（调用 DeepSeek 的 `stream=True`）
- [ ] 前端可通过 `EventSource` 或 `fetch` + `ReadableStream` 消费

### 3.4 错误处理体系

```
工具调用失败 → 工具返回友好提示（不抛异常）
  ↓
AgentExecutor 捕获 → 记录日志 → 向用户说明降级结果
  ↓
FastAPI 全局异常处理器 → 返回 {"error": "…", "detail": "…"}
```

---

## 四、代码规范（PEP 8 + 中文注释）

- 每个 `.py` 文件头部写模块说明（中文）
- 每个函数/类写 docstring（中文，三引号内）
- 关键逻辑行尾加简短注释
- 日志使用 `logging` 模块，格式：`[时间] [级别] [模块] 消息`
- `config.py` 是所有配置的唯一入口，其他地方不直接读 `os.environ`

---

## 五、README.md 内容规格

```markdown
# 多工具智能助手 Agent

## 功能概述（一段话 + 支持的 5 个工具列表）

## 架构图（Mermaid flowchart：用户 → FastAPI → Agent → Tools）

## 快速开始
### 1. 克隆项目
### 2. 安装依赖（pip install -r requirements.txt）
### 3. 配置环境变量（cp .env.example .env → 填入 Key）
### 4. 启动服务（uvicorn app.main:app --reload）
### 5. 调用示例（curl 命令）

## API 文档
### POST /chat — 普通对话
### POST /chat/stream — 流式对话

## 示例对话（3-5 个场景截图/文本）

## 项目结构说明

## 技术栈
```

---

## 六、生成规则（必须遵守）

1. **按序号顺序生成**，不要跳文件
2. **每个文件完整输出**，禁止占位符
3. **代码 + 注释同时输出**，注释用简体中文
4. **依赖版本精确**（如 `langchain==0.3.x`，不写 `>=`）
5. **所有 Key 统一定义在 `.env.example`**，代码中不硬编码任何凭证
6. **Dockerfile 用多阶段构建**（builder + runner），减小镜像体积
