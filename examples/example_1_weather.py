"""
示例 1：天气查询 — 单工具调用。
演示 Agent 如何调用天气查询工具获取城市天气。
"""

import sys
from pathlib import Path

# 将项目根目录加入 Python 路径
sys.path.insert(0, str(Path(__file__).parent.parent))

from app.agent import create_agent, chat_sync
from dotenv import load_dotenv

load_dotenv()


def main():
    print("=" * 60)
    print("示例 1：天气查询")
    print("=" * 60)

    agent = create_agent()

    queries = [
        "北京今天天气怎么样？",
        "东京现在多少度？",
    ]

    for q in queries:
        print(f"\n[用户] {q}")
        reply = chat_sync(agent, q)
        print(f"[助手] {reply}")
        print("-" * 40)


if __name__ == "__main__":
    main()
