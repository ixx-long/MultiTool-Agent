"""
FastAPI Web 服务入口。
提供两个对话接口：
- POST /chat        — 普通（非流式）对话
- POST /chat/stream — SSE 流式对话
"""

import json
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware

from app.config import HOST, PORT, LOG_LEVEL, validate_config
from app.agent import create_agent, stream_chat, chat_sync
from app.utils import setup_logging

logger = setup_logging(__name__)

# ─── 全局 Agent 实例 ─────────────────────────────────────
_agent = None


def get_agent():
    """获取全局 AgentExecutor 实例（延迟初始化）。"""
    global _agent
    if _agent is None:
        _agent = create_agent()
    return _agent


# ─── 请求/响应模型 ──────────────────────────────────────


class ChatRequest(BaseModel):
    """对话请求模型。"""

    message: str = Field(
        description="用户输入的文本消息",
        min_length=1,
        max_length=4096,
    )
    session_id: Optional[str] = Field(
        default=None,
        description="会话 ID（用于多轮对话）。不传则每次都是新对话",
    )


class ChatResponse(BaseModel):
    """非流式对话响应模型。"""

    reply: str = Field(description="Agent 的回复内容")
    session_id: Optional[str] = None


class HealthResponse(BaseModel):
    """健康检查响应。"""

    status: str
    model: str
    tools: int


# ─── 应用生命周期 ────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 生命周期管理。
    启动时校验配置和初始化 Agent，关闭时清理资源。
    """
    # 启动
    logger.info("多工具智能助手启动中...")
    config_errors = validate_config()
    if config_errors:
        for err in config_errors:
            logger.error(f"配置错误: {err}")
        logger.error("请检查 .env 文件配置后重启服务")
    else:
        logger.info("配置校验通过")
    try:
        get_agent()
        logger.info("Agent 初始化成功")
    except Exception as e:
        logger.error(f"Agent 初始化失败: {e}")
    yield
    # 关闭
    logger.info("服务已停止")


# ─── 创建 FastAPI 应用 ──────────────────────────────────

app = FastAPI(
    title="多工具智能助手 Agent",
    description=(
        "基于 LangChain + DeepSeek 的多工具智能对话服务，"
        "集成天气、搜索、数学、知识库、日期时间五大工具"
    ),
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 中间件（允许前端跨域访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── API 端点 ────────────────────────────────────────────


@app.get("/", response_model=HealthResponse)
async def root():
    """健康检查端点。"""
    try:
        agent = get_agent()
        model_name = "deepseek-chat"
        if hasattr(agent, "agent") and hasattr(agent.agent, "llm"):
            model_name = getattr(agent.agent.llm, "model_name", "deepseek-chat")
        return HealthResponse(
            status="healthy",
            model=model_name,
            tools=len(agent.tools),
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"服务未就绪: {e}")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    普通对话接口（非流式）。

    发送用户消息，返回 Agent 的完整回复。
    支持多轮对话（通过 session_id 区分会话）。

    Example:
        curl -X POST http://localhost:8000/chat \
          -H "Content-Type: application/json" \
          -d '{"message": "北京今天天气怎么样？"}'
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="消息不能为空")

    try:
        agent = get_agent()
        reply = chat_sync(agent, request.message)
        return ChatResponse(
            reply=reply,
            session_id=request.session_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=500, detail=f"Agent 初始化失败: {e}")
    except Exception as e:
        logger.error(f"/chat 接口异常: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"对话处理出错: {e}")


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    流式对话接口（SSE）。

    发送用户消息，通过 Server-Sent Events 实时返回 Agent 的回复 token。
    前端可使用 EventSource 或 fetch + ReadableStream 消费。

    SSE 事件格式:
        data: {"type": "token", "content": "..."}       — 文本 token
        data: {"type": "tool_start", "tool": "...", ...}  — 工具调用开始
        data: {"type": "tool_end", "tool": "...", ...}    — 工具调用结束
        data: {"type": "done"}                              — 对话结束

    Example:
        curl -X POST http://localhost:8000/chat/stream \
          -H "Content-Type: application/json" \
          -d '{"message": "3乘以7加5等于多少？"}' --no-buffer
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="消息不能为空")

    try:
        agent = get_agent()
    except ValueError as e:
        raise HTTPException(status_code=500, detail=f"Agent 初始化失败: {e}")

    async def event_generator():
        try:
            async for event in stream_chat(agent, request.message):
                yield event
        except Exception as e:
            logger.error(f"流式生成异常: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
        },
    )


# ─── 启动入口 ────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn

    logger.info(f"启动服务: http://{HOST}:{PORT}")
    uvicorn.run(
        "app.main:app",
        host=HOST,
        port=PORT,
        log_level=LOG_LEVEL.lower(),
        reload=True,  # 开发模式热重载
    )
