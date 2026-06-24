"""
公共工具模块。
提供日志初始化、结果格式化、异常包装等通用功能。
"""

import logging
import json


def setup_logging(name: str) -> logging.Logger:
    """
    初始化并返回指定名称的 logger。

    日志格式: [时间] [级别] [模块名] 消息内容

    Args:
        name: logger 名称，通常传 __name__。

    Returns:
        配置好的 Logger 实例。
    """
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            fmt="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


def safe_tool_result(success: bool, data: str, error: str | None = None) -> str:
    """
    将工具执行结果格式化为统一的字符串响应。

    Args:
        success: 是否成功。
        data: 成功时的数据或失败时的降级信息。
        error: 失败时的错误描述（仅 success=False 时使用）。

    Returns:
        格式化后的结果字符串。
    """
    if success:
        return data
    fallback_msg = f"⚠️ 工具执行遇到问题：{error}。已使用降级策略：{data}" if error else data
    return fallback_msg


def parse_json_safely(text: str, default: dict | None = None) -> dict:
    """
    安全解析 JSON 字符串，解析失败返回默认值。

    Args:
        text: JSON 字符串。
        default: 解析失败时的默认值，默认为空字典。

    Returns:
        解析后的字典。
    """
    if default is None:
        default = {}
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return default
