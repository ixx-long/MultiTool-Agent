"""
示例 4：多工具联合调用。
演示 Agent 在一次对话中协调多个工具完成复杂任务。
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from app.agent import create_agent, chat_sync
from dotenv import load_dotenv

load_dotenv()


def main():
    print("=" * 60)
    print("示例 4：多工具联合调用")
    print("=" * 60)

    agent = create_agent()

    # 需要多个工具配合的复杂问题
    queries = [
        "今天是星期几？帮我算一下距离明年春节还有多少天。",
        "搜索一下 DeepSeek 的最新信息，然后告诉我知识库里有没有 LangChain 相关的资料。",
        "先查纽约现在的时间，再查纽约的天气。",
    ]

    for q in queries:
        print(f"\n[用户] {q}")
        reply = chat_sync(agent, q)
        print(f"[助手] {reply}")
        print("-" * 40)


if __name__ == "__main__":
    main()
