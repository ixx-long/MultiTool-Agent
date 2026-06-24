"""
Agent 核心模块。
负责初始化 LangChain AgentExecutor，管理工具注册、对话记忆和流式输出。
这是整个应用的中枢——连接 LLM、工具和对话历史。
"""

import json
from typing import AsyncIterator, Optional
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

from app.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    MEMORY_WINDOW_SIZE,
)
from app.tools import TOOLS
from app.utils import setup_logging

logger = setup_logging(__name__)

# ─── System Prompt ────────────────────────────────────────
SYSTEM_PROMPT = """你是一个多工具智能助手，可以调用以下工具来帮助用户解决问题：

1. **datetime_query** — 日期时间查询（当前时间、时区转换、星期几、日期差）
2. **weather_query** — 天气查询（城市实时天气）
3. **web_search** — 网页搜索（DuckDuckGo 搜索引擎）
4. **calculator** — 数学计算（求值、化简、解方程、展开）
5. **knowledge_search** — 知识库检索（本地技术文档搜索）

## 工作规则
- 根据用户问题，选择合适的工具。不需要工具时直接回答。
- 如果需要多个工具配合，可以依次调用。
- 工具调用失败时，向用户说明情况并提供替代建议。
- 用简洁清晰的中文回答，代码或数据用代码块展示。
- 如果用户的问题超出你的能力范围，诚实告知并提供替代方案。
"""


def _build_prompt() -> ChatPromptTemplate:
    """
    构建 Agent 使用的 ChatPromptTemplate。

    Returns:
        包含 system prompt、chat history、human input 和 agent_scratchpad 的模板。
    """
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )


def create_agent() -> AgentExecutor:
    """
    创建并返回配置好的 AgentExecutor 实例。

    包含 LLM（DeepSeek）、5 个工具、对话窗口记忆和提示词模板。

    Returns:
        可直接调用 invoke() 或 astream() 的 AgentExecutor。

    Raises:
        ValueError: DeepSeek API Key 未配置时抛出。
    """
    if not DEEPSEEK_API_KEY:
        raise ValueError(
            "DEEPSEEK_API_KEY 未配置！请在项目根目录创建 .env 文件，"
            "并参照 .env.example 填入你的 DeepSeek API Key。"
        )

    # ─── LLM ──────────────────────────────────────────────
    llm = ChatOpenAI(
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        temperature=0.7,
        streaming=True,  # 启用流式输出
        verbose=False,
    )

    # ─── Memory ───────────────────────────────────────────
    memory = ConversationBufferWindowMemory(
        k=MEMORY_WINDOW_SIZE,
        memory_key="chat_history",
        return_messages=True,
        input_key="input",
    )

    # ─── Agent ────────────────────────────────────────────
    prompt = _build_prompt()
    agent = create_tool_calling_agent(
        llm=llm,
        tools=TOOLS,
        prompt=prompt,
    )

    # ─── Executor ─────────────────────────────────────────
    agent_executor = AgentExecutor(
        agent=agent,
        tools=TOOLS,
        memory=memory,
        verbose=True,  # 开发阶段打印详细日志
        handle_parsing_errors=True,  # 解析错误时友好处理
        max_iterations=8,  # 限制最大工具调用次数，防止无限循环
        return_intermediate_steps=False,
    )

    logger.info(
        f"Agent 初始化完成 | 模型: {DEEPSEEK_MODEL} | "
        f"工具数量: {len(TOOLS)} | 记忆窗口: {MEMORY_WINDOW_SIZE} 轮"
    )
    return agent_executor


async def stream_chat(
    agent_executor: AgentExecutor,
    user_message: str,
    chat_history: Optional[list] = None,
) -> AsyncIterator[str]:
    """
    流式执行 Agent 对话，逐 token 产出结果。

    使用 LangChain 的 astream_events API 捕获 LLM 的流式 token
    并通过 AsyncGenerator 逐条产出 SSE 事件。

    Args:
        agent_executor: 已初始化的 AgentExecutor。
        user_message: 用户输入的文本。
        chat_history: 可选的对话历史覆盖（用于无状态场景）。

    Yields:
        str: SSE 格式的事件字符串 "data: {json}\n\n"。
    """
    logger.info(f"收到用户消息: {user_message[:100]}...")

    try:
        # 准备输入
        agent_input = {"input": user_message}
        if chat_history is not None:
            agent_input["chat_history"] = chat_history

        # 使用 astream_events 获取流式 token
        async for event in agent_executor.astream_events(agent_input, version="v2"):
            kind = event.get("event")

            # LLM 输出的 token
            if kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    token = chunk.content
                    yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

            # 工具调用开始
            elif kind == "on_tool_start":
                tool_name = event.get("name", "unknown")
                tool_input = event.get("data", {}).get("input", {})
                logger.info(f"调用工具: {tool_name}, 参数: {tool_input}")
                yield f"data: {json.dumps({'type': 'tool_start', 'tool': tool_name, 'input': str(tool_input)}, ensure_ascii=False)}\n\n"

            # 工具调用完成
            elif kind == "on_tool_end":
                tool_name = event.get("name", "unknown")
                output = event.get("data", {}).get("output", "")
                logger.info(f"工具完成: {tool_name}")
                yield f"data: {json.dumps({'type': 'tool_end', 'tool': tool_name, 'output': str(output)[:200]}, ensure_ascii=False)}\n\n"

        # 流式结束
        yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"

    except Exception as e:
        logger.error(f"Agent 流式对话异常: {e}", exc_info=True)
        yield f"data: {json.dumps({'type': 'error', 'content': f'对话处理出错：{str(e)}'}, ensure_ascii=False)}\n\n"


def chat_sync(agent_executor: AgentExecutor, user_message: str) -> str:
    """
    同步（非流式）执行一次对话。

    Args:
        agent_executor: AgentExecutor 实例。
        user_message: 用户消息。

    Returns:
        Agent 的完整回复文本。
    """
    try:
        result = agent_executor.invoke({"input": user_message})
        return result.get("output", "抱歉，未能生成回复。")
    except Exception as e:
        logger.error(f"Agent 同步对话异常: {e}", exc_info=True)
        return f"对话处理出错：{str(e)}。请重试。"
