"""
日期时间查询工具。
支持获取当前时间、时区转换、日期计算等操作。
"""

from datetime import datetime, timedelta
from typing import Optional
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool
import pytz

from app.utils import setup_logging, safe_tool_result

logger = setup_logging(__name__)

# ─── 常用时区映射 ─────────────────────────────────────────
TIMEZONE_MAP = {
    "北京": "Asia/Shanghai",
    "上海": "Asia/Shanghai",
    "中国": "Asia/Shanghai",
    "纽约": "America/New_York",
    "伦敦": "Europe/London",
    "东京": "Asia/Tokyo",
    "巴黎": "Europe/Paris",
    "悉尼": "Australia/Sydney",
    "洛杉矶": "America/Los_Angeles",
    "UTC": "UTC",
}


class DateTimeInput(BaseModel):
    """
    日期时间查询参数。
    """
    query_type: str = Field(
        description="查询类型：'current'（当前时间）、'convert'（时区转换）、'weekday'（星期几）、'days_between'（日期差）",
    )
    datetime_str: Optional[str] = Field(
        default=None,
        description="待处理的日期时间字符串，格式 YYYY-MM-DD HH:MM 或 YYYY-MM-DD",
    )
    timezone: Optional[str] = Field(
        default=None,
        description="时区名称，如 '北京'、'纽约'、'伦敦'、'东京'。默认使用北京时间",
    )
    target_timezone: Optional[str] = Field(
        default=None,
        description="目标时区名称（仅 query_type='convert' 时使用）",
    )
    end_datetime_str: Optional[str] = Field(
        default=None,
        description="结束日期字符串（仅 query_type='days_between' 时使用）",
    )


def _resolve_timezone(name: Optional[str]) -> str:
    """将中文时区名转为 pytz 时区字符串。"""
    if name is None:
        return "Asia/Shanghai"
    return TIMEZONE_MAP.get(name, "Asia/Shanghai")


def _query_datetime(
    query_type: str,
    datetime_str: Optional[str] = None,
    timezone: Optional[str] = None,
    target_timezone: Optional[str] = None,
    end_datetime_str: Optional[str] = None,
) -> str:
    """
    执行日期时间查询的核心函数。

    Args:
        query_type: 查询类型。
        datetime_str: 输入日期时间字符串。
        timezone: 源时区。
        target_timezone: 目标时区。
        end_datetime_str: 结束日期（计算日期差时使用）。

    Returns:
        格式化后的查询结果字符串。
    """
    try:
        tz_name = _resolve_timezone(timezone)
        tz = pytz.timezone(tz_name)

        if query_type == "current":
            now = datetime.now(tz)
            weekdays = ["一", "二", "三", "四", "五", "六", "日"]
            return (
                f"当前时间（{timezone or '北京'}）："
                f"{now.strftime('%Y年%m月%d日 %H:%M:%S')}"
                f"（星期{weekdays[now.weekday()]}）"
            )

        elif query_type == "weekday":
            if not datetime_str:
                return safe_tool_result(False, "请提供日期字符串（格式：YYYY-MM-DD）", "缺少日期参数")
            dt = datetime.strptime(datetime_str.strip(), "%Y-%m-%d")
            weekdays = ["一", "二", "三", "四", "五", "六", "日"]
            return f"{datetime_str} 是星期{weekdays[dt.weekday()]}"

        elif query_type == "convert":
            if not datetime_str:
                return safe_tool_result(False, "请提供待转换的日期时间", "缺少日期时间参数")
            target_tz_name = _resolve_timezone(target_timezone)
            target_tz = pytz.timezone(target_tz_name)
            try:
                dt = datetime.strptime(datetime_str.strip(), "%Y-%m-%d %H:%M")
            except ValueError:
                dt = datetime.strptime(datetime_str.strip(), "%Y-%m-%d")
            dt_localized = tz.localize(dt)
            dt_converted = dt_localized.astimezone(target_tz)
            return (
                f"{datetime_str}（{timezone or '北京'}时间）\n"
                f"= {dt_converted.strftime('%Y-%m-%d %H:%M')}（{target_timezone or '纽约'}时间）"
            )

        elif query_type == "days_between":
            if not datetime_str or not end_datetime_str:
                return safe_tool_result(False, "请提供起始和结束日期", "缺少日期参数")
            dt1 = datetime.strptime(datetime_str.strip(), "%Y-%m-%d")
            dt2 = datetime.strptime(end_datetime_str.strip(), "%Y-%m-%d")
            diff = abs((dt2 - dt1).days)
            return f"{datetime_str} 到 {end_datetime_str} 相差 {diff} 天"

        else:
            return safe_tool_result(
                False,
                "支持的查询类型：current（当前时间）、weekday（星期几）、convert（时区转换）、days_between（日期差）",
                f"不支持的查询类型 '{query_type}'",
            )

    except ValueError as e:
        logger.warning(f"日期时间解析失败: {e}")
        return safe_tool_result(
            False,
            f"日期格式有误，请使用 YYYY-MM-DD 或 YYYY-MM-DD HH:MM 格式。当前时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            str(e),
        )
    except Exception as e:
        logger.error(f"日期时间工具异常: {e}", exc_info=True)
        return safe_tool_result(
            False,
            f"获取时间失败，当前系统时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
            str(e),
        )


# ─── 创建工具 ─────────────────────────────────────────────
datetime_tool = StructuredTool.from_function(
    func=_query_datetime,
    name="datetime_query",
    description=(
        "日期时间查询工具。支持以下操作："
        "1) 'current' - 获取指定时区的当前时间；"
        "2) 'weekday' - 查询某个日期是星期几；"
        "3) 'convert' - 在不同时区之间转换时间；"
        "4) 'days_between' - 计算两个日期之间相差的天数。"
        "时区支持中文名称（北京、纽约、伦敦、东京等）。"
    ),
    args_schema=DateTimeInput,
)
