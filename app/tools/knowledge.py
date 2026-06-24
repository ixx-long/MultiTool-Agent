"""
知识库检索工具。
基于本地 JSON 知识库文件进行模糊匹配检索，
支持按关键词和标题搜索。
"""

import json
import os
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

from app.utils import setup_logging, safe_tool_result

logger = setup_logging(__name__)

# 知识库文件路径（相对于本文件）
KNOWLEDGE_BASE_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.json")


class KnowledgeInput(BaseModel):
    """知识库检索参数。"""

    query: str = Field(description="检索关键词或问题")
    search_mode: str = Field(
        default="keyword",
        description="检索模式：'keyword'（关键词匹配）、'title'（标题搜索）、'all'（全文搜索）",
    )


def _load_knowledge_base() -> list[dict]:
    """
    加载本地知识库文件。

    Returns:
        知识库条目列表。加载失败返回空列表。
    """
    try:
        with open(KNOWLEDGE_BASE_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return data.get("entries", [])
    except FileNotFoundError:
        logger.error(f"知识库文件不存在: {KNOWLEDGE_BASE_PATH}")
        return []
    except json.JSONDecodeError as e:
        logger.error(f"知识库文件 JSON 解析失败: {e}")
        return []
    except Exception as e:
        logger.error(f"加载知识库异常: {e}", exc_info=True)
        return []


def _search_knowledge(query: str, search_mode: str = "keyword") -> str:
    """
    检索本地知识库。

    Args:
        query: 检索关键词或问题。
        search_mode: 检索模式。

    Returns:
        格式化的检索结果字符串。
    """
    if not query or not query.strip():
        return safe_tool_result(False, "请提供检索关键词", "检索词为空")

    query = query.strip().lower()
    entries = _load_knowledge_base()

    if not entries:
        return safe_tool_result(
            False,
            "知识库暂不可用（文件缺失或为空）。请联系管理员添加知识内容。",
            "知识库为空",
        )

    matched = []

    for entry in entries:
        title = entry.get("title", "")
        content = entry.get("content", "")
        keywords = [k.lower() for k in entry.get("keywords", [])]

        if search_mode == "keyword":
            # 关键词匹配：query 中的词是否出现在 keywords 列表或标题中
            if any(query in kw or kw in query for kw in keywords) or query in title.lower():
                matched.append(entry)

        elif search_mode == "title":
            if query in title.lower():
                matched.append(entry)

        elif search_mode == "all":
            full_text = f"{title} {content} {' '.join(keywords)}".lower()
            if query in full_text:
                matched.append(entry)

    if not matched:
        return (
            f"未找到与 '{query}' 相关的知识条目。请尝试其他关键词。"
            f"知识库当前包含 {len(entries)} 条记录。"
        )

    lines = [f"知识库检索结果（'{query}'，共 {len(matched)} 条匹配）："]
    for m in matched:
        lines.append(f"\n### {m['title']}")
        lines.append(m["content"])
        lines.append(f"关键词：{'、'.join(m.get('keywords', []))}")

    return "\n".join(lines)


knowledge_tool = StructuredTool.from_function(
    func=_search_knowledge,
    name="knowledge_search",
    description=(
        "知识库检索工具。搜索本地知识库中的技术文档和学习资料。"
        "支持三种模式：keyword（关键词匹配）、title（标题搜索）、all（全文搜索）。"
        "知识库涵盖 Python、LangChain、FastAPI、DeepSeek、Docker 等技术主题。"
    ),
    args_schema=KnowledgeInput,
)
