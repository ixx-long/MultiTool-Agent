"""
示例 3：数学计算 — 单工具调用。
演示 Agent 使用 sympy 进行数学表达式求值和解方程。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.agent import create_agent, chat_sync
from dotenv import load_dotenv

load_dotenv()


def main():
    print("=" * 60)
    print("示例 3：数学计算")
    print("=" * 60)

    agent = create_agent()

    queries = [
        "计算 (123 + 456) * 789 的结果",
        "解方程：x^2 - 5x + 6 = 0",
        "计算 sin(pi/4) 加 sqrt(2) 的值",
    ]

    for q in queries:
        print(f"\n[用户] {q}")
        reply = chat_sync(agent, q)
        print(f"[助手] {reply}")
        print("-" * 40)


if __name__ == "__main__":
    main()
