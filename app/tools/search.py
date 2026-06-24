"""
网页搜索工具。
基于 DuckDuckGo 搜索引擎，提供无 API Key 的网页搜索能力。
"""

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool
from duckduckgo_search import DDGS

from app.utils import setup_logging, safe_tool_result

logger = setup_logging(__name__)


class SearchInput(BaseModel):
    """网页搜索参数。"""

    query: str = Field(description="搜索关键词")
    max_results: int = Field(
        default=5,
        description="返回的最大结果数量（默认 5，最多 10）",
    )


def _search_web(query: str, max_results: int = 5) -> str:
    """
    使用 DuckDuckGo 执行网页搜索。

    Args:
        query: 搜索关键词。
        max_results: 返回结果数量上限。

    Returns:
        格式化的搜索结果字符串。
    """
    if not query or not query.strip():
        return safe_tool_result(False, "请提供搜索关键词", "搜索词为空")

    query = query.strip()
    max_results = min(max(max_results, 1), 10)  # 限制 1-10

    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))

        if not results:
            return f"未找到与 '{query}' 相关的结果，请尝试更换关键词。"

        lines = [f"搜索 '{query}' 结果（共 {len(results)} 条）："]
        for i, r in enumerate(results, 1):
            title = r.get("title", "无标题")
            href = r.get("href", "无链接")
            body = r.get("body", "无摘要")
            # 截断过长的摘要
            if len(body) > 150:
                body = body[:150] + "..."
            lines.append(f"\n{i}. {title}")
            lines.append(f"   {body}")
            lines.append(f"   {href}")

        return "\n".join(lines)

    except Exception as e:
        logger.error(f"网页搜索异常: {e}", exc_info=True)
        return safe_tool_result(
            False,
            "抱歉，暂时无法完成搜索。请稍后重试或尝试其他关键词。",
            str(e),
        )


search_tool = StructuredTool.from_function(
    func=_search_web,
    name="web_search",
    description=(
        "网页搜索工具。使用 DuckDuckGo 搜索引擎搜索互联网内容，"
        "返回相关网页的标题、摘要和链接。适合查找实时信息、新闻、百科知识等。"
    ),
    args_schema=SearchInput,
)
