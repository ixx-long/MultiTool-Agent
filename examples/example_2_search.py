"""
示例 2：网页搜索 — 单工具调用。
演示 Agent 使用 DuckDuckGo 搜索实时信息。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.agent import create_agent, chat_sync
from dotenv import load_dotenv

load_dotenv()


def main():
    print("=" * 60)
    print("示例 2：网页搜索")
    print("=" * 60)

    agent = create_agent()

    queries = [
        "搜索一下最近关于人工智能的新闻",
        "帮我查一下 Python 3.13 的新特性",
    ]

    for q in queries:
        print(f"\n[用户] {q}")
        reply = chat_sync(agent, q)
        print(f"[助手] {reply}")
        print("-" * 40)


if __name__ == "__main__":
    main()
