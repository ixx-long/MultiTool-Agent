"""
配置管理模块。
统一从 .env 文件和环境变量读取所有配置项，
项目中所有配置访问必须通过本模块，禁止直接读取 os.environ。
"""

import os
from dotenv import load_dotenv

# 加载 .env 文件（项目根目录）
load_dotenv()

# ─── DeepSeek API ─────────────────────────────────────────
DEEPSEEK_API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
DEEPSEEK_BASE_URL = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
DEEPSEEK_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")

# ─── 天气 API（优先级：和风天气 > OpenWeatherMap > mock） ────
QWEATHER_API_KEY = os.getenv("QWEATHER_API_KEY", "")
OPENWEATHERMAP_API_KEY = os.getenv("OPENWEATHERMAP_API_KEY", "")

# ─── 服务配置 ─────────────────────────────────────────────
HOST = os.getenv("HOST", "0.0.0.0")
PORT = int(os.getenv("PORT", "8000"))
LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")

# ─── Agent 配置 ───────────────────────────────────────────
MEMORY_WINDOW_SIZE = int(os.getenv("MEMORY_WINDOW_SIZE", "5"))


def validate_config() -> list[str]:
    """
    校验必需的配置项是否已设置。

    Returns:
        list[str]: 缺失/无效配置项的描述列表，空列表表示全部通过。
    """
    errors = []
    if not DEEPSEEK_API_KEY:
        errors.append("DEEPSEEK_API_KEY 未设置，请在 .env 文件中配置")
    if not DEEPSEEK_BASE_URL:
        errors.append("DEEPSEEK_BASE_URL 未设置")
    if not DEEPSEEK_MODEL:
        errors.append("DEEPSEEK_MODEL 未设置")
    return errors
