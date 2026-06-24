"""
示例 5：流式输出 — 演示 SSE 实时 token 推送。
使用 httpx 异步客户端消费流式 API。

运行前请先启动服务：
    python -m app.main
"""

import sys
import json
import asyncio
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
from dotenv import load_dotenv

load_dotenv()


async def main():
    print("=" * 60)
    print("示例 5：流式输出（SSE）")
    print("=" * 60)

    url = "http://localhost:8000/chat/stream"
    message = "你好！请用计算器算一下 123 * 456，然后告诉我今天星期几。"

    print(f"\n[用户] {message}")
    print("[助手] ", end="", flush=True)

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream(
                "POST",
                url,
                json={"message": message},
            ) as response:
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]  # 去掉 "data: " 前缀
                        try:
                            data = json.loads(data_str)
                            event_type = data.get("type")

                            if event_type == "token":
                                print(data.get("content", ""), end="", flush=True)
                            elif event_type == "tool_start":
                                print(f"\n[调用工具: {data.get('tool')}]")
                            elif event_type == "tool_end":
                                print(f"[工具完成: {data.get('tool')}]")
                            elif event_type == "done":
                                print("\n\n对话完成")
                            elif event_type == "error":
                                print(f"\n错误: {data.get('content')}")
                        except json.JSONDecodeError:
                            pass
    except httpx.ConnectError:
        print("\n无法连接到服务。请先启动服务：python -m app.main")
    except Exception as e:
        print(f"\n异常: {e}")


if __name__ == "__main__":
    asyncio.run(main())
