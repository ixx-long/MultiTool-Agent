"""
工具模块包。
汇集所有 Agent 可用工具，通过 TOOLS 列表统一导出。
"""

from app.tools.datetime_tool import datetime_tool
from app.tools.calculator import calculator_tool
from app.tools.weather import weather_tool
from app.tools.search import search_tool
from app.tools.knowledge import knowledge_tool

TOOLS = [datetime_tool, calculator_tool, weather_tool, search_tool, knowledge_tool]
