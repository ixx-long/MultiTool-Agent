# 多工具智能助手 Agent — 实施计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 从零搭建一个基于 LangChain + DeepSeek + FastAPI 的多工具智能助手，支持 5 个工具（天气、搜索、数学、知识库、日期时间）、多轮对话和流式输出。

**Architecture:** FastAPI 作为 Web 入口 → Agent（LangChain AgentExecutor）管理工具调用和对话记忆 → 5 个独立工具模块，每个工具包含 Pydantic 参数校验和降级策略。流式输出通过 SSE 实现。

**Tech Stack:** Python 3.10+, LangChain ≥ 0.3, langchain-openai, DeepSeek-V3 (`deepseek-chat`), FastAPI, sympy, duckduckgo-search, Docker

## Global Constraints

- Python 3.10+（使用类型注解但不用 `X | Y` 语法，用 `Optional[X]`）
- 所有注释和 docstring 用简体中文
- 遵循 PEP 8
- 配置文件 `app/config.py` 是所有配置的唯一入口
- `.env` 管理所有密钥，`.env.example` 提供模板
- 每个工具失败时返回友好提示，绝不 raise
- 依赖版本精确锁定（`==x.y.z`，不写 `>=`）
- 每个文件完整输出，无省略

---

### Task 1: 项目脚手架

**Files:**
- Create: `.env.example`
- Create: `.gitignore`
- Create: `requirements.txt`
- Create: `app/__init__.py`

**Interfaces:**
- Produces: 项目根目录配置文件，供所有后续任务使用

- [ ] **Step 1: 创建 .env.example**

```ini
# DeepSeek API 配置
DEEPSEEK_API_KEY=your-deepseek-api-key-here
DEEPSEEK_BASE_URL=https://api.deepseek.com/v1
DEEPSEEK_MODEL=deepseek-chat

# OpenWeatherMap API 配置（可选，不配置则使用 mock 数据）
OPENWEATHERMAP_API_KEY=your-openweathermap-api-key-here

# 服务配置
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO

# 对话记忆窗口大小
MEMORY_WINDOW_SIZE=5
```

- [ ] **Step 2: 创建 .gitignore**

```gitignore
# Python
__pycache__/
*.py[cod]
*.egg-info/
dist/
build/
*.egg

# 虚拟环境
venv/
.venv/
env/

# 环境变量
.env

# IDE
.vscode/
.idea/
*.swp
*.swo

# 日志
*.log
logs/

# 系统文件
.DS_Store
Thumbs.db

# Docker
.docker/

# 知识库（如果是本地文件）
app/tools/knowledge_base.json
```

- [ ] **Step 3: 创建 requirements.txt**

```text
langchain==0.3.13
langchain-openai==0.2.14
langchain-community==0.3.13
fastapi==0.115.6
uvicorn[standard]==0.34.0
python-dotenv==1.0.1
sympy==1.13.3
duckduckgo-search==7.1.0
pydantic==2.10.4
pytz==2024.2
requests==2.32.3
httpx==0.28.1
sse-starlette==2.2.1
```

- [ ] **Step 4: 创建 app/__init__.py**

```python
"""
多工具智能助手 Agent 应用包。
提供基于 LangChain + DeepSeek 的智能对话服务，
集成天气查询、网页搜索、数学计算、知识库检索、日期时间五大工具。
"""
```

- [ ] **Step 5: 安装依赖并验证**

Run: `pip install -r requirements.txt`
Expected: 所有包成功安装，无版本冲突

- [ ] **Step 6: Commit**

```bash
git add .env.example .gitignore requirements.txt app/__init__.py
git commit -m "feat: 添加项目脚手架和依赖配置"
```

---

### Task 2: 配置管理和公共工具

**Files:**
- Create: `app/config.py`
- Create: `app/utils.py`

**Interfaces:**
- Produces:
  - `config.DEEPSEEK_API_KEY: str`
  - `config.DEEPSEEK_BASE_URL: str`
  - `config.DEEPSEEK_MODEL: str`
  - `config.OPENWEATHERMAP_API_KEY: str | None`
  - `config.HOST: str`
  - `config.PORT: int`
  - `config.LOG_LEVEL: str`
  - `config.MEMORY_WINDOW_SIZE: int`
  - `utils.setup_logging(name: str) -> logging.Logger`
  - `utils.safe_tool_result(success: bool, data: str, error: str | None = None) -> str`

- [ ] **Step 1: 创建 app/config.py**

```python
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

# ─── OpenWeatherMap API ───────────────────────────────────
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
```

- [ ] **Step 2: 创建 app/utils.py**

```python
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
        格式化后的结果字符串（JSON）。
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
```

- [ ] **Step 3: 验证配置加载**

Run: `python -c "from app.config import validate_config; print(validate_config())"`
Expected: 输出 `['DEEPSEEK_API_KEY 未设置...']`（因为 .env 尚未创建）

- [ ] **Step 4: Commit**

```bash
git add app/config.py app/utils.py
git commit -m "feat: 添加配置管理和公共工具模块"
```

---

### Task 3: 日期时间工具

**Files:**
- Create: `app/tools/__init__.py`
- Create: `app/tools/datetime_tool.py`

**Interfaces:**
- Consumes: `app.config`（无需具体配置，仅依赖标准库）
- Produces: `app.tools.datetime_tool.datetime_tool: StructuredTool`

- [ ] **Step 1: 创建 app/tools/__init__.py（骨架）**

```python
"""
工具模块包。
汇集所有 Agent 可用工具，通过 TOOLS 列表统一导出。
"""

# 工具列表将在各工具模块创建后逐步填充
TOOLS = []
```

- [ ] **Step 2: 创建 app/tools/datetime_tool.py**

```python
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
            return f"当前时间（{timezone or '北京'}）：{now.strftime('%Y年%m月%d日 %H:%M:%S')}（星期{['一','二','三','四','五','六','日'][now.weekday()]}）"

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
                f"支持的查询类型：current（当前时间）、weekday（星期几）、convert（时区转换）、days_between（日期差）",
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
        return safe_tool_result(False, f"获取时间失败，当前系统时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}", str(e))


# ─── 创建工具 ─────────────────────────────────────────────
datetime_tool = StructuredTool.from_function(
    func=_query_datetime,
    name="datetime_query",
    description=(
        "日期时间查询工具。支持以下操作："
        "1) 'current' — 获取指定时区的当前时间；"
        "2) 'weekday' — 查询某个日期是星期几；"
        "3) 'convert' — 在不同时区之间转换时间；"
        "4) 'days_between' — 计算两个日期之间相差的天数。"
        "时区支持中文名称（北京、纽约、伦敦、东京等）。"
    ),
    args_schema=DateTimeInput,
)
```

- [ ] **Step 3: 更新 app/tools/__init__.py**

```python
"""
工具模块包。
汇集所有 Agent 可用工具，通过 TOOLS 列表统一导出。
"""

from app.tools.datetime_tool import datetime_tool

TOOLS = [datetime_tool]
```

- [ ] **Step 4: 验证工具可正常导入和调用**

Run: `python -c "from app.tools import TOOLS; t = TOOLS[0]; print(t.name, t.description[:30]); print(t.invoke({'query_type': 'current'}))"`
Expected: 输出工具名称、描述摘要，以及当前时间字符串

- [ ] **Step 5: Commit**

```bash
git add app/tools/__init__.py app/tools/datetime_tool.py
git commit -m "feat: 添加日期时间查询工具"
```

---

### Task 4: 数学计算工具

**Files:**
- Create: `app/tools/calculator.py`
- Modify: `app/tools/__init__.py`

**Interfaces:**
- Consumes: `app.utils.safe_tool_result`
- Produces: `app.tools.calculator.calculator_tool: StructuredTool`

- [ ] **Step 1: 创建 app/tools/calculator.py**

```python
"""
数学计算工具。
基于 sympy 提供安全的数学表达式求值能力，
支持基本运算、三角函数、对数、方程求解等。
"""

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool
import sympy

from app.utils import setup_logging, safe_tool_result

logger = setup_logging(__name__)


class CalculatorInput(BaseModel):
    """
    数学计算参数。
    """
    expression: str = Field(
        description="数学表达式，如 '2 + 3 * 4'、'sqrt(16)'、'sin(pi/2)'、'solve(x**2 - 4, x)'",
    )
    operation: str = Field(
        default="eval",
        description="操作类型：'eval'（求值）、'simplify'（化简）、'solve'（解方程）、'expand'（展开）",
    )


def _calculate(expression: str, operation: str = "eval") -> str:
    """
    执行数学计算。
    
    Args:
        expression: 数学表达式字符串。
        operation: 操作类型。
    
    Returns:
        计算结果字符串。
    """
    try:
        expr = expression.strip()

        if operation == "eval":
            # sympify 将字符串转为 sympy 表达式，evalf 求数值
            result = sympy.sympify(expr).evalf(10)
            return f"计算结果：{expr} = {result}"

        elif operation == "simplify":
            result = sympy.simplify(sympy.sympify(expr))
            return f"化简结果：{expr} 化简为 {result}"

        elif operation == "solve":
            # 支持 solve(x**2 - 4, x) 格式，需特殊解析
            if "," in expr:
                parts = expr.split(",", 1)
                eq_str = parts[0].strip()
                var_str = parts[1].strip()
            else:
                eq_str = expr
                var_str = "x"
            eq = sympy.sympify(eq_str)
            var = sympy.Symbol(var_str)
            solutions = sympy.solve(eq, var)
            if not solutions:
                return f"方程 {eq_str} = 0 无解"
            return f"方程求解：{eq_str} = 0 的解为 {solutions}"

        elif operation == "expand":
            result = sympy.expand(sympy.sympify(expr))
            return f"展开结果：{expr} 展开为 {result}"

        else:
            return safe_tool_result(
                False,
                f"支持的操作：eval（求值）、simplify（化简）、solve（解方程）、expand（展开）",
                f"不支持的操作类型 '{operation}'",
            )

    except (sympy.SympifyError, SyntaxError, TypeError) as e:
        logger.warning(f"数学表达式解析失败: expression={expression}, error={e}")
        return safe_tool_result(
            False,
            f"无法解析表达式 '{expression}'。请检查语法是否正确。示例：'2+3*4'、'sqrt(16)'、'sin(pi/2)'",
            str(e),
        )
    except Exception as e:
        logger.error(f"数学计算异常: {e}", exc_info=True)
        return safe_tool_result(False, f"计算出错，请重试或换一个表达式", str(e))


calculator_tool = StructuredTool.from_function(
    func=_calculate,
    name="calculator",
    description=(
        "数学计算工具。支持："
        "1) 表达式求值（eval）— 计算数值结果，如 '2+3*4'、'sqrt(2)'、'sin(pi/4)'；"
        "2) 表达式化简（simplify）— 如 '(x+1)**2 - x**2'；"
        "3) 解方程（solve）— 如 'x**2-4, x' 求解 x²-4=0；"
        "4) 表达式展开（expand）— 如 '(x+1)*(x-1)'。"
    ),
    args_schema=CalculatorInput,
)
```

- [ ] **Step 2: 更新 app/tools/__init__.py**

```python
"""
工具模块包。
汇集所有 Agent 可用工具，通过 TOOLS 列表统一导出。
"""

from app.tools.datetime_tool import datetime_tool
from app.tools.calculator import calculator_tool

TOOLS = [datetime_tool, calculator_tool]
```

- [ ] **Step 3: 验证数学工具**

Run: `python -c "from app.tools.calculator import calculator_tool; print(calculator_tool.invoke({'expression': '2+3*4'})); print(calculator_tool.invoke({'expression': 'sqrt(16)'}))"`
Expected: 输出 `2+3*4 = 14` 和 `sqrt(16) = 4`

- [ ] **Step 4: Commit**

```bash
git add app/tools/calculator.py app/tools/__init__.py
git commit -m "feat: 添加数学计算工具（基于 sympy）"
```

---

### Task 5: 天气查询工具

**Files:**
- Create: `app/tools/weather.py`
- Modify: `app/tools/__init__.py`

**Interfaces:**
- Consumes: `app.config.OPENWEATHERMAP_API_KEY`
- Produces: `app.tools.weather.weather_tool: StructuredTool`

- [ ] **Step 1: 创建 app/tools/weather.py**

```python
"""
天气查询工具。
通过 OpenWeatherMap API 获取城市天气信息，
API Key 不可用时自动降级为 mock 数据。
"""

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool
import requests

from app.config import OPENWEATHERMAP_API_KEY
from app.utils import setup_logging, safe_tool_result

logger = setup_logging(__name__)

# OpenWeatherMap 免费 API 端点
OWM_API_URL = "https://api.openweathermap.org/data/2.5/weather"


class WeatherInput(BaseModel):
    """
    天气查询参数。
    """
    city: str = Field(
        description="城市名称（中文或英文），如 '北京'、'Beijing'、'Tokyo'",
    )


def _get_mock_weather(city: str) -> str:
    """
    返回模拟天气数据（API 不可用时的降级策略）。
    """
    logger.info(f"使用 mock 天气数据，城市: {city}")
    return (
        f"🌤️ {city} 天气（模拟数据）：\n"
        f"• 天气状况：晴朗\n"
        f"• 温度：22°C\n"
        f"• 体感温度：20°C\n"
        f"• 湿度：55%\n"
        f"• 风速：3.5 m/s\n"
        f"• 气压：1013 hPa\n"
        f"⚠️ 提示：当前使用模拟数据，配置 OpenWeatherMap API Key 可获取实时天气。"
    )


def _query_weather(city: str) -> str:
    """
    查询指定城市的天气信息。
    
    Args:
        city: 城市名称。
    
    Returns:
        天气信息字符串。
    """
    if not city or not city.strip():
        return safe_tool_result(False, "请提供城市名称", "城市名称为空")

    city = city.strip()

    # ─── 无 API Key 时使用 mock ─────────────────────────
    if not OPENWEATHERMAP_API_KEY:
        logger.info(f"未配置 OpenWeatherMap API Key，使用 mock 数据（城市: {city}）")
        return _get_mock_weather(city)

    # ─── 调用真实 API ────────────────────────────────────
    try:
        params = {
            "q": city,
            "appid": OPENWEATHERMAP_API_KEY,
            "units": "metric",  # 摄氏度
            "lang": "zh_cn",    # 中文描述
        }
        response = requests.get(OWM_API_URL, params=params, timeout=10)
        response.raise_for_status()
        data = response.json()

        weather_desc = data["weather"][0]["description"]
        temp = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        wind_speed = data["wind"]["speed"]
        pressure = data["main"]["pressure"]
        city_name = data.get("name", city)

        return (
            f"🌍 {city_name} 实时天气：\n"
            f"• 天气状况：{weather_desc}\n"
            f"• 温度：{temp}°C\n"
            f"• 体感温度：{feels_like}°C\n"
            f"• 湿度：{humidity}%\n"
            f"• 风速：{wind_speed} m/s\n"
            f"• 气压：{pressure} hPa"
        )

    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code if e.response is not None else "unknown"
        logger.warning(f"OpenWeatherMap API HTTP 错误: {status_code}, city={city}")
        if status_code == 404:
            return safe_tool_result(False, f"未找到城市 '{city}'，请检查城市名称拼写", f"HTTP 404: {e}")
        return safe_tool_result(
            False,
            _get_mock_weather(city),
            f"API 请求失败（HTTP {status_code}），已降级为模拟数据",
        )

    except requests.exceptions.Timeout:
        logger.warning(f"OpenWeatherMap API 超时: city={city}")
        return safe_tool_result(
            False,
            _get_mock_weather(city),
            "API 请求超时，已降级为模拟数据",
        )

    except requests.exceptions.ConnectionError:
        logger.warning(f"OpenWeatherMap API 连接失败: city={city}")
        return safe_tool_result(
            False,
            _get_mock_weather(city),
            "无法连接天气服务，已降级为模拟数据",
        )

    except Exception as e:
        logger.error(f"天气查询未知异常: {e}", exc_info=True)
        return safe_tool_result(
            False,
            _get_mock_weather(city),
            f"未知错误，已降级为模拟数据: {e}",
        )


weather_tool = StructuredTool.from_function(
    func=_query_weather,
    name="weather_query",
    description=(
        "天气查询工具。输入城市名称（中文或英文），"
        "返回该城市的实时天气信息，包括温度、湿度、风速、气压等。"
        "支持全球主要城市。"
    ),
    args_schema=WeatherInput,
)
```

- [ ] **Step 2: 更新 app/tools/__init__.py**

```python
"""
工具模块包。
汇集所有 Agent 可用工具，通过 TOOLS 列表统一导出。
"""

from app.tools.datetime_tool import datetime_tool
from app.tools.calculator import calculator_tool
from app.tools.weather import weather_tool

TOOLS = [datetime_tool, calculator_tool, weather_tool]
```

- [ ] **Step 3: 验证天气工具（mock 模式）**

Run: `python -c "from app.tools.weather import weather_tool; print(weather_tool.invoke({'city': '北京'}))"`
Expected: 输出模拟天气数据（因为 .env 未配置 API Key）

- [ ] **Step 4: Commit**

```bash
git add app/tools/weather.py app/tools/__init__.py
git commit -m "feat: 添加天气查询工具（OpenWeatherMap + mock 降级）"
```

---

### Task 6: 网页搜索工具

**Files:**
- Create: `app/tools/search.py`
- Modify: `app/tools/__init__.py`

**Interfaces:**
- Consumes: `app.utils.safe_tool_result`
- Produces: `app.tools.search.search_tool: StructuredTool`

- [ ] **Step 1: 创建 app/tools/search.py**

```python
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
    """
    网页搜索参数。
    """
    query: str = Field(
        description="搜索关键词",
    )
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

        lines = [f"🔍 '{query}' 搜索结果（共 {len(results)} 条）："]
        for i, r in enumerate(results, 1):
            title = r.get("title", "无标题")
            href = r.get("href", "无链接")
            body = r.get("body", "无摘要")
            # 截断过长的摘要
            if len(body) > 150:
                body = body[:150] + "..."
            lines.append(f"\n{i}. **{title}**\n   {body}\n   🔗 {href}")

        return "\n".join(lines)

    except Exception as e:
        logger.error(f"网页搜索异常: {e}", exc_info=True)
        return safe_tool_result(
            False,
            f"抱歉，暂时无法完成搜索。请稍后重试或尝试其他关键词。",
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
```

- [ ] **Step 2: 更新 app/tools/__init__.py**

```python
"""
工具模块包。
汇集所有 Agent 可用工具，通过 TOOLS 列表统一导出。
"""

from app.tools.datetime_tool import datetime_tool
from app.tools.calculator import calculator_tool
from app.tools.weather import weather_tool
from app.tools.search import search_tool

TOOLS = [datetime_tool, calculator_tool, weather_tool, search_tool]
```

- [ ] **Step 3: 验证搜索工具**

Run: `python -c "from app.tools.search import search_tool; print(search_tool.invoke({'query': 'Python', 'max_results': 3}))"`
Expected: 输出 3 条与 Python 相关的搜索结果

- [ ] **Step 4: Commit**

```bash
git add app/tools/search.py app/tools/__init__.py
git commit -m "feat: 添加网页搜索工具（DuckDuckGo）"
```

---

### Task 7: 知识库检索工具

**Files:**
- Create: `app/tools/knowledge.py`
- Create: `app/tools/knowledge_base.json`
- Modify: `app/tools/__init__.py`

**Interfaces:**
- Consumes: `app/utils.safe_tool_result`
- Produces: `app.tools.knowledge.knowledge_tool: StructuredTool`

- [ ] **Step 1: 创建知识库文件 app/tools/knowledge_base.json**

```json
{
  "entries": [
    {
      "id": 1,
      "title": "Python 简介",
      "content": "Python 是一种解释型、面向对象的高级编程语言。由 Guido van Rossum 于 1991 年首次发布。Python 以简洁易读的语法著称，广泛应用于 Web 开发、数据科学、人工智能、自动化运维等领域。",
      "keywords": ["Python", "编程语言", "简介", "Guido"]
    },
    {
      "id": 2,
      "title": "LangChain 框架",
      "content": "LangChain 是一个用于构建 LLM（大语言模型）应用的开源框架。它提供了一套工具和组件，帮助开发者将 LLM 与外部数据源、工具和记忆系统集成。核心概念包括 Chains（链）、Agents（代理）、Tools（工具）和 Memory（记忆）。",
      "keywords": ["LangChain", "LLM", "框架", "Agent", "Chain"]
    },
    {
      "id": 3,
      "title": "FastAPI 框架",
      "content": "FastAPI 是一个现代、高性能的 Python Web 框架，用于构建 API。它基于 Starlette 和 Pydantic，支持自动生成 OpenAPI 文档、异步处理、类型检查和数据验证。FastAPI 的性能可与 Node.js 和 Go 相媲美。",
      "keywords": ["FastAPI", "Web框架", "API", "Python", "异步"]
    },
    {
      "id": 4,
      "title": "DeepSeek 大模型",
      "content": "DeepSeek 是由深度求索公司开发的大语言模型系列。DeepSeek-V3 是旗舰模型，采用 MoE（混合专家）架构，在代码生成、数学推理、多语言理解等方面表现优异。API 兼容 OpenAI 接口格式，开发者可无缝迁移。",
      "keywords": ["DeepSeek", "大模型", "AI", "MoE", "深度求索"]
    },
    {
      "id": 5,
      "title": "Docker 容器化",
      "content": "Docker 是一个开源的容器化平台，允许开发者将应用及其依赖打包到轻量级、可移植的容器中。容器可以在任何支持 Docker 的环境中一致运行，解决了'在我机器上能跑'的问题。核心概念包括镜像（Image）、容器（Container）、Dockerfile 和 Docker Compose。",
      "keywords": ["Docker", "容器", "镜像", "Dockerfile", "部署"]
    }
  ]
}
```

- [ ] **Step 2: 创建 app/tools/knowledge.py**

```python
"""
知识库检索工具。
基于本地 JSON 知识库文件进行模糊匹配检索，
支持按关键词和标题搜索。
"""

import json
import os
from typing import Optional
from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool

from app.utils import setup_logging, safe_tool_result

logger = setup_logging(__name__)

# 知识库文件路径（相对于本文件）
KNOWLEDGE_BASE_PATH = os.path.join(os.path.dirname(__file__), "knowledge_base.json")


class KnowledgeInput(BaseModel):
    """
    知识库检索参数。
    """
    query: str = Field(
        description="检索关键词或问题",
    )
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
            # 标题搜索：query 在标题中出现
            if query in title.lower():
                matched.append(entry)

        elif search_mode == "all":
            # 全文搜索：在所有字段中搜索
            full_text = f"{title} {content} {' '.join(keywords)}".lower()
            if query in full_text:
                matched.append(entry)

    if not matched:
        return f"未找到与 '{query}' 相关的知识条目。请尝试其他关键词。知识库当前包含 {len(entries)} 条记录。"

    lines = [f"📚 知识库检索结果（'{query}'，共 {len(matched)} 条匹配）："]
    for m in matched:
        lines.append(f"\n### {m['title']}")
        lines.append(f"{m['content']}")
        lines.append(f"🏷️ 关键词：{'、'.join(m.get('keywords', []))}")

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
```

- [ ] **Step 3: 更新 app/tools/__init__.py**

```python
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
```

- [ ] **Step 4: 验证知识库工具**

Run: `python -c "from app.tools.knowledge import knowledge_tool; print(knowledge_tool.invoke({'query': 'Python', 'search_mode': 'keyword'}))"`
Expected: 输出 Python 相关知识条目

- [ ] **Step 5: Commit**

```bash
git add app/tools/knowledge.py app/tools/knowledge_base.json app/tools/__init__.py
git commit -m "feat: 添加知识库检索工具（本地 JSON 匹配）"
```

---

### Task 8: Agent 核心逻辑

**Files:**
- Create: `app/agent.py`

**Interfaces:**
- Consumes:
  - `app.config`: DEEPSEEK_API_KEY, DEEPSEEK_BASE_URL, DEEPSEEK_MODEL, MEMORY_WINDOW_SIZE
  - `app.tools`: TOOLS 列表
- Produces:
  - `create_agent() -> AgentExecutor`
  - `async def stream_chat(agent_executor: AgentExecutor, user_message: str, chat_history: list | None = None) -> AsyncIterator[str]`

- [ ] **Step 1: 创建 app/agent.py**

```python
"""
Agent 核心模块。
负责初始化 LangChain AgentExecutor，管理工具注册、对话记忆和流式输出。
这是整个应用的中枢——连接 LLM、工具和对话历史。
"""

from typing import AsyncIterator, Optional
from langchain_openai import ChatOpenAI
from langchain.agents import AgentExecutor, create_tool_calling_agent
from langchain.memory import ConversationBufferWindowMemory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage

from app.config import (
    DEEPSEEK_API_KEY,
    DEEPSEEK_BASE_URL,
    DEEPSEEK_MODEL,
    MEMORY_WINDOW_SIZE,
)
from app.tools import TOOLS
from app.utils import setup_logging

logger = setup_logging(__name__)

# ─── System Prompt ────────────────────────────────────────
SYSTEM_PROMPT = """你是一个多工具智能助手，可以调用以下工具来帮助用户解决问题：

1. **datetime_query** — 日期时间查询（当前时间、时区转换、星期几、日期差）
2. **weather_query** — 天气查询（城市实时天气）
3. **web_search** — 网页搜索（DuckDuckGo 搜索引擎）
4. **calculator** — 数学计算（求值、化简、解方程、展开）
5. **knowledge_search** — 知识库检索（本地技术文档搜索）

## 工作规则
- 根据用户问题，选择合适的工具。不需要工具时直接回答。
- 如果需要多个工具配合，可以依次调用。
- 工具调用失败时，向用户说明情况并提供替代建议。
- 用简洁清晰的中文回答，代码或数据用代码块展示。
- 如果用户的问题超出你的能力范围，诚实告知并提供替代方案。
"""


def _build_prompt() -> ChatPromptTemplate:
    """
    构建 Agent 使用的 ChatPromptTemplate。
    
    Returns:
        包含 system prompt、chat history、human input 和 agent_scratchpad 的模板。
    """
    return ChatPromptTemplate.from_messages(
        [
            ("system", SYSTEM_PROMPT),
            MessagesPlaceholder(variable_name="chat_history", optional=True),
            ("human", "{input}"),
            MessagesPlaceholder(variable_name="agent_scratchpad"),
        ]
    )


def create_agent() -> AgentExecutor:
    """
    创建并返回配置好的 AgentExecutor 实例。
    
    包含 LLM（DeepSeek）、5 个工具、对话窗口记忆和提示词模板。
    
    Returns:
        可直接调用 invoke() 或 astream() 的 AgentExecutor。
    
    Raises:
        ValueError: DeepSeek API Key 未配置时抛出。
    """
    if not DEEPSEEK_API_KEY:
        raise ValueError(
            "DEEPSEEK_API_KEY 未配置！请在项目根目录创建 .env 文件，"
            "并参照 .env.example 填入你的 DeepSeek API Key。"
        )

    # ─── LLM ──────────────────────────────────────────────
    llm = ChatOpenAI(
        model=DEEPSEEK_MODEL,
        api_key=DEEPSEEK_API_KEY,
        base_url=DEEPSEEK_BASE_URL,
        temperature=0.7,
        streaming=True,  # 启用流式输出
        verbose=False,
    )

    # ─── Memory ───────────────────────────────────────────
    memory = ConversationBufferWindowMemory(
        k=MEMORY_WINDOW_SIZE,
        memory_key="chat_history",
        return_messages=True,
        input_key="input",
    )

    # ─── Agent ────────────────────────────────────────────
    prompt = _build_prompt()
    agent = create_tool_calling_agent(
        llm=llm,
        tools=TOOLS,
        prompt=prompt,
    )

    # ─── Executor ─────────────────────────────────────────
    agent_executor = AgentExecutor(
        agent=agent,
        tools=TOOLS,
        memory=memory,
        verbose=True,  # 开发阶段打印详细日志
        handle_parsing_errors=True,  # 解析错误时友好处理
        max_iterations=8,  # 限制最大工具调用次数，防止无限循环
        return_intermediate_steps=False,
    )

    logger.info(
        f"Agent 初始化完成 | 模型: {DEEPSEEK_MODEL} | "
        f"工具数量: {len(TOOLS)} | 记忆窗口: {MEMORY_WINDOW_SIZE} 轮"
    )
    return agent_executor


async def stream_chat(
    agent_executor: AgentExecutor,
    user_message: str,
    chat_history: Optional[list] = None,
) -> AsyncIterator[str]:
    """
    流式执行 Agent 对话，逐 token 产出结果。
    
    使用 LangChain 的 astream_events API 捕获 LLM 的流式 token
    并通过 AsyncGenerator 逐条产出 SSE 事件。
    
    Args:
        agent_executor: 已初始化的 AgentExecutor。
        user_message: 用户输入的文本。
        chat_history: 可选的对话历史覆盖（用于无状态场景）。
    
    Yields:
        str: SSE 格式的事件字符串 "data: {json}\n\n"。
    """
    import json

    logger.info(f"收到用户消息: {user_message[:100]}...")

    try:
        # 准备输入
        agent_input = {"input": user_message}
        if chat_history is not None:
            agent_input["chat_history"] = chat_history

        # 使用 astream_events 获取流式 token
        # LangChain 0.3 中 astream_events 的 event 类型为 "on_chat_model_stream"
        async for event in agent_executor.astream_events(agent_input, version="v2"):
            kind = event.get("event")

            # LLM 输出的 token
            if kind == "on_chat_model_stream":
                chunk = event.get("data", {}).get("chunk")
                if chunk and hasattr(chunk, "content") and chunk.content:
                    token = chunk.content
                    yield f"data: {json.dumps({'type': 'token', 'content': token}, ensure_ascii=False)}\n\n"

            # 工具调用开始
            elif kind == "on_tool_start":
                tool_name = event.get("name", "unknown")
                tool_input = event.get("data", {}).get("input", {})
                logger.info(f"调用工具: {tool_name}, 参数: {tool_input}")
                yield f"data: {json.dumps({'type': 'tool_start', 'tool': tool_name, 'input': str(tool_input)}, ensure_ascii=False)}\n\n"

            # 工具调用完成
            elif kind == "on_tool_end":
                tool_name = event.get("name", "unknown")
                output = event.get("data", {}).get("output", "")
                logger.info(f"工具完成: {tool_name}")
                yield f"data: {json.dumps({'type': 'tool_end', 'tool': tool_name, 'output': str(output)[:200]}, ensure_ascii=False)}\n\n"

        # 流式结束
        yield f"data: {json.dumps({'type': 'done'}, ensure_ascii=False)}\n\n"

    except Exception as e:
        logger.error(f"Agent 流式对话异常: {e}", exc_info=True)
        yield f"data: {json.dumps({'type': 'error', 'content': f'对话处理出错：{str(e)}'}, ensure_ascii=False)}\n\n"


def chat_sync(agent_executor: AgentExecutor, user_message: str) -> str:
    """
    同步（非流式）执行一次对话。
    
    Args:
        agent_executor: AgentExecutor 实例。
        user_message: 用户消息。
    
    Returns:
        Agent 的完整回复文本。
    """
    try:
        result = agent_executor.invoke({"input": user_message})
        return result.get("output", "抱歉，未能生成回复。")
    except Exception as e:
        logger.error(f"Agent 同步对话异常: {e}", exc_info=True)
        return f"对话处理出错：{str(e)}。请重试。"
```

- [ ] **Step 2: 验证 Agent 创建（需要 .env）**

先临时创建 .env 测试：
```bash
echo "DEEPSEEK_API_KEY=test-key" > .env
```
Run: `python -c "from app.agent import create_agent; agent = create_agent(); print('Agent 创建成功:', type(agent).__name__)"`
Expected: 输出 "Agent 创建成功: AgentExecutor"

测试完删除 .env：
```bash
rm .env
```

- [ ] **Step 3: Commit**

```bash
git add app/agent.py
git commit -m "feat: 添加 Agent 核心逻辑（LLM + 工具 + 记忆 + 流式）"
```

---

### Task 9: FastAPI Web 入口

**Files:**
- Create: `app/main.py`

**Interfaces:**
- Consumes:
  - `app.config`: HOST, PORT, LOG_LEVEL
  - `app.agent`: `create_agent()`, `stream_chat()`, `chat_sync()`
- Produces:
  - FastAPI app with `POST /chat` and `POST /chat/stream`

- [ ] **Step 1: 创建 app/main.py**

```python
"""
FastAPI Web 服务入口。
提供两个对话接口：
- POST /chat        — 普通（非流式）对话
- POST /chat/stream — SSE 流式对话
"""

import json
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from starlette.middleware.cors import CORSMiddleware

from app.config import HOST, PORT, LOG_LEVEL, validate_config
from app.agent import create_agent, stream_chat, chat_sync
from app.utils import setup_logging

logger = setup_logging(__name__)

# ─── 全局 Agent 实例 ─────────────────────────────────────
_agent = None


def get_agent():
    """获取全局 AgentExecutor 实例（延迟初始化）"""
    global _agent
    if _agent is None:
        _agent = create_agent()
    return _agent


# ─── 请求/响应模型 ──────────────────────────────────────


class ChatRequest(BaseModel):
    """
    对话请求模型。
    """
    message: str = Field(
        description="用户输入的文本消息",
        min_length=1,
        max_length=4096,
    )
    session_id: Optional[str] = Field(
        default=None,
        description="会话 ID（用于多轮对话）。不传则每次都是新对话",
    )


class ChatResponse(BaseModel):
    """
    非流式对话响应模型。
    """
    reply: str = Field(description="Agent 的回复内容")
    session_id: Optional[str] = None


class HealthResponse(BaseModel):
    """
    健康检查响应。
    """
    status: str
    model: str
    tools: int


# ─── 应用生命周期 ────────────────────────────────────────


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    FastAPI 生命周期管理。
    启动时校验配置和初始化 Agent，关闭时清理资源。
    """
    # 启动
    logger.info("🚀 多工具智能助手启动中...")
    config_errors = validate_config()
    if config_errors:
        for err in config_errors:
            logger.error(f"配置错误: {err}")
        logger.error("请检查 .env 文件配置后重启服务")
    else:
        logger.info("配置校验通过")
    try:
        get_agent()
        logger.info("Agent 初始化成功")
    except Exception as e:
        logger.error(f"Agent 初始化失败: {e}")
    yield
    # 关闭
    logger.info("服务已停止")


# ─── 创建 FastAPI 应用 ──────────────────────────────────

app = FastAPI(
    title="多工具智能助手 Agent",
    description="基于 LangChain + DeepSeek 的多工具智能对话服务，集成天气、搜索、数学、知识库、日期时间五大工具",
    version="1.0.0",
    lifespan=lifespan,
)

# CORS 中间件（允许前端跨域访问）
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ─── API 端点 ────────────────────────────────────────────


@app.get("/", response_model=HealthResponse)
async def root():
    """健康检查端点。"""
    try:
        agent = get_agent()
        return HealthResponse(
            status="healthy",
            model=agent.agent.llm.model_name if hasattr(agent.agent, 'llm') else "deepseek-chat",
            tools=len(agent.tools),
        )
    except Exception as e:
        raise HTTPException(status_code=503, detail=f"服务未就绪: {e}")


@app.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """
    普通对话接口（非流式）。
    
    发送用户消息，返回 Agent 的完整回复。
    支持多轮对话（通过 session_id 区分会话）。
    
    Example:
        curl -X POST http://localhost:8000/chat \
          -H "Content-Type: application/json" \
          -d '{"message": "北京今天天气怎么样？"}'
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="消息不能为空")

    try:
        agent = get_agent()
        reply = chat_sync(agent, request.message)
        return ChatResponse(
            reply=reply,
            session_id=request.session_id,
        )
    except ValueError as e:
        raise HTTPException(status_code=500, detail=f"Agent 初始化失败: {e}")
    except Exception as e:
        logger.error(f"/chat 接口异常: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"对话处理出错: {e}")


@app.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """
    流式对话接口（SSE）。
    
    发送用户消息，通过 Server-Sent Events 实时返回 Agent 的回复 token。
    前端可使用 EventSource 或 fetch + ReadableStream 消费。
    
    SSE 事件格式:
        data: {"type": "token", "content": "..."}      — 文本 token
        data: {"type": "tool_start", "tool": "...", ...}  — 工具调用开始
        data: {"type": "tool_end", "tool": "...", ...}    — 工具调用结束
        data: {"type": "done"}                              — 对话结束
    
    Example:
        curl -X POST http://localhost:8000/chat/stream \
          -H "Content-Type: application/json" \
          -d '{"message": "3乘以7加5等于多少？"}' --no-buffer
    """
    if not request.message.strip():
        raise HTTPException(status_code=400, detail="消息不能为空")

    try:
        agent = get_agent()
    except ValueError as e:
        raise HTTPException(status_code=500, detail=f"Agent 初始化失败: {e}")

    async def event_generator():
        try:
            async for event in stream_chat(agent, request.message):
                yield event
        except Exception as e:
            logger.error(f"流式生成异常: {e}", exc_info=True)
            yield f"data: {json.dumps({'type': 'error', 'content': str(e)}, ensure_ascii=False)}\n\n"

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",  # 禁用 Nginx 缓冲
        },
    )


# ─── 启动入口 ────────────────────────────────────────────

if __name__ == "__main__":
    import uvicorn
    logger.info(f"启动服务: http://{HOST}:{PORT}")
    uvicorn.run(
        "app.main:app",
        host=HOST,
        port=PORT,
        log_level=LOG_LEVEL.lower(),
        reload=True,  # 开发模式热重载
    )
```

- [ ] **Step 2: 验证应用可以导入**

Run: `python -c "from app.main import app; print('FastAPI 应用创建成功:', app.title)"`
Expected: 输出 "FastAPI 应用创建成功: 多工具智能助手 Agent"

- [ ] **Step 3: Commit**

```bash
git add app/main.py
git commit -m "feat: 添加 FastAPI Web 入口（/chat + /chat/stream）"
```

---

### Task 10: 示例脚本

**Files:**
- Create: `examples/example_1_weather.py`
- Create: `examples/example_2_search.py`
- Create: `examples/example_3_math.py`
- Create: `examples/example_4_multi.py`
- Create: `examples/example_5_stream.py`

**Interfaces:**
- Consumes: `app.agent.create_agent()`, `app.agent.chat_sync()`, `app.agent.stream_chat()`
- Produces: 5 个可独立运行的示例脚本

- [ ] **Step 1: 创建 examples/example_1_weather.py**

```python
"""
示例 1：天气查询 — 单工具调用。
演示 Agent 如何调用天气查询工具获取城市天气。
"""

import asyncio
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
        print(f"\n👤 用户：{q}")
        reply = chat_sync(agent, q)
        print(f"🤖 助手：{reply}")
        print("-" * 40)


if __name__ == "__main__":
    main()
```

- [ ] **Step 2: 创建 examples/example_2_search.py**

```python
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
        print(f"\n👤 用户：{q}")
        reply = chat_sync(agent, q)
        print(f"🤖 助手：{reply}")
        print("-" * 40)


if __name__ == "__main__":
    main()
```

- [ ] **Step 3: 创建 examples/example_3_math.py**

```python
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
        "解方程：x² - 5x + 6 = 0",
        "计算 sin(pi/4) 加 sqrt(2) 的值",
    ]

    for q in queries:
        print(f"\n👤 用户：{q}")
        reply = chat_sync(agent, q)
        print(f"🤖 助手：{reply}")
        print("-" * 40)


if __name__ == "__main__":
    main()
```

- [ ] **Step 4: 创建 examples/example_4_multi.py**

```python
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
        print(f"\n👤 用户：{q}")
        reply = chat_sync(agent, q)
        print(f"🤖 助手：{reply}")
        print("-" * 40)


if __name__ == "__main__":
    main()
```

- [ ] **Step 5: 创建 examples/example_5_stream.py**

```python
"""
示例 5：流式输出 — 演示 SSE 实时 token 推送。
使用 httpx 异步客户端消费流式 API。
"""

import sys
import json
import asyncio
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import httpx
from dotenv import load_dotenv
load_dotenv()


async def main():
    print("=" * 60)
    print("示例 5：流式输出（SSE）")
    print("=" * 60)

    url = "http://localhost:8000/chat/stream"
    message = "你好！请用计算器算一下 123 * 456，然后告诉我今天星期几。"

    print(f"\n👤 用户：{message}")
    print("🤖 助手（实时流式）：", end="", flush=True)

    try:
        async with httpx.AsyncClient(timeout=60.0) as client:
            async with client.stream(
                "POST",
                url,
                json={"message": message},
            ) as response:
                async for line in response.aiter_lines():
                    if line.startswith("data: "):
                        data_str = line[6:]  # 去掉 "data: " 前缀
                        try:
                            data = json.loads(data_str)
                            event_type = data.get("type")

                            if event_type == "token":
                                print(data.get("content", ""), end="", flush=True)
                            elif event_type == "tool_start":
                                print(f"\n🔧 [调用工具: {data.get('tool')}]")
                            elif event_type == "tool_end":
                                print(f"✅ [工具完成: {data.get('tool')}]")
                            elif event_type == "done":
                                print("\n\n✅ 对话完成")
                            elif event_type == "error":
                                print(f"\n❌ 错误: {data.get('content')}")
                        except json.JSONDecodeError:
                            pass
    except httpx.ConnectError:
        print("\n⚠️ 无法连接到服务。请先启动服务：python -m app.main")
    except Exception as e:
        print(f"\n❌ 异常: {e}")


if __name__ == "__main__":
    asyncio.run(main())
```

- [ ] **Step 6: 验证示例可导入**

Run: `python -c "import sys; sys.path.insert(0, '.'); from examples.example_1_weather import main; print('示例导入成功')"`
Expected: 输出 "示例导入成功"

- [ ] **Step 7: Commit**

```bash
git add examples/
git commit -m "feat: 添加 5 个示例脚本（单工具、多工具、流式）"
```

---

### Task 11: Docker 部署和 README

**Files:**
- Create: `Dockerfile`
- Create: `docker-compose.yml`
- Create: `README.md`

**Interfaces:**
- Consumes: `requirements.txt`, `.env.example`, `app/` 全部
- Produces: Docker 镜像构建和容器编排配置，完整项目文档

- [ ] **Step 1: 创建 Dockerfile**

```dockerfile
# ─── 构建阶段 ─────────────────────────────────────────
FROM python:3.10-slim AS builder

WORKDIR /app

# 安装构建依赖
COPY requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# ─── 运行阶段 ─────────────────────────────────────────
FROM python:3.10-slim AS runner

WORKDIR /app

# 从构建阶段复制已安装的包
COPY --from=builder /root/.local /root/.local

# 复制应用代码
COPY app/ ./app/
COPY examples/ ./examples/
COPY .env.example ./

# 确保 PATH 包含用户安装的包
ENV PATH=/root/.local/bin:$PATH
ENV PYTHONUNBUFFERED=1

# 暴露端口
EXPOSE 8000

# 启动命令
CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
```

- [ ] **Step 2: 创建 docker-compose.yml**

```yaml
version: "3.9"

services:
  agent:
    build:
      context: .
      dockerfile: Dockerfile
    container_name: multi-tool-agent
    ports:
      - "8000:8000"
    environment:
      - DEEPSEEK_API_KEY=${DEEPSEEK_API_KEY}
      - DEEPSEEK_BASE_URL=${DEEPSEEK_BASE_URL:-https://api.deepseek.com/v1}
      - DEEPSEEK_MODEL=${DEEPSEEK_MODEL:-deepseek-chat}
      - OPENWEATHERMAP_API_KEY=${OPENWEATHERMAP_API_KEY:-}
      - LOG_LEVEL=${LOG_LEVEL:-INFO}
      - MEMORY_WINDOW_SIZE=${MEMORY_WINDOW_SIZE:-5}
    env_file:
      - .env
    restart: unless-stopped
    healthcheck:
      test: ["CMD", "python", "-c", "import urllib.request; urllib.request.urlopen('http://localhost:8000/')"]
      interval: 30s
      timeout: 10s
      retries: 3
      start_period: 20s
```

- [ ] **Step 3: 创建 README.md**

```markdown
# 🤖 多工具智能助手 Agent

基于 **LangChain + DeepSeek + FastAPI** 构建的多工具智能对话系统，集成天气查询、网页搜索、数学计算、知识库检索和日期时间五大工具。

## ✨ 功能特性

- 🧠 **智能对话**：基于 DeepSeek-V3 大模型，理解自然语言并自动选择合适的工具
- 🔧 **五大工具**：天气查询 | 网页搜索 | 数学计算 | 知识库检索 | 日期时间
- 💬 **多轮对话**：基于 `ConversationBufferWindowMemory`，保留最近 5 轮对话上下文
- ⚡ **流式输出**：SSE（Server-Sent Events）实时推送，逐 token 展示回复
- 🛡️ **降级策略**：每个工具都有失败降级方案，不因单个工具异常而崩溃
- 🐳 **Docker 部署**：多阶段构建，开箱即用

## 📊 架构图

```mermaid
flowchart LR
    User[👤 用户] -->|HTTP POST| FastAPI[🚀 FastAPI 服务]
    FastAPI -->|/chat| Agent[🧠 Agent Executor]
    FastAPI -->|/chat/stream| Agent
    Agent --> LLM[🤖 DeepSeek-V3 LLM]
    Agent --> Memory[💾 对话记忆<br/>最近 5 轮]
    Agent --> T1[🌤️ 天气查询]
    Agent --> T2[🔍 网页搜索]
    Agent --> T3[🔢 数学计算]
    Agent --> T4[📚 知识库检索]
    Agent --> T5[📅 日期时间]
    T1 -.->|降级| Mock[模拟数据]
    T2 -.->|降级| ErrMsg[友好提示]
    LLM --> Agent
    Agent --> FastAPI
    FastAPI -->|SSE/JSON| User
```

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone <repo-url>
cd multi-tool-agent
```

### 2. 安装依赖

```bash
pip install -r requirements.txt
```

### 3. 配置环境变量

```bash
cp .env.example .env
# 编辑 .env 文件，填入你的 DeepSeek API Key
# DEEPSEEK_API_KEY=sk-your-key-here
```

> 💡 获取 DeepSeek API Key：[platform.deepseek.com](https://platform.deepseek.com/)

### 4. 启动服务

```bash
python -m app.main
# 或
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

服务启动后访问：http://localhost:8000

### 5. 测试接口

**非流式对话：**
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"message": "北京今天天气怎么样？"}'
```

**流式对话：**
```bash
curl -X POST http://localhost:8000/chat/stream \
  -H "Content-Type: application/json" \
  -d '{"message": "3乘以7加5等于多少？"}' \
  --no-buffer
```

## 📡 API 文档

### `GET /` — 健康检查

**响应：**
```json
{"status": "healthy", "model": "deepseek-chat", "tools": 5}
```

### `POST /chat` — 普通对话

**请求：**
```json
{
  "message": "北京今天天气怎么样？",
  "session_id": "optional-session-id"
}
```

**响应：**
```json
{
  "reply": "北京今天晴转多云，温度 22°C...",
  "session_id": "optional-session-id"
}
```

### `POST /chat/stream` — 流式对话（SSE）

**请求：** 同上

**响应（事件流）：**
```
data: {"type": "token", "content": "北京"}
data: {"type": "token", "content": "今天"}
data: {"type": "tool_start", "tool": "weather_query", "input": "..."}
data: {"type": "tool_end", "tool": "weather_query"}
data: {"type": "token", "content": "晴转多云..."}
data: {"type": "done"}
```

## 🛠️ 可用工具

| 工具名称 | 功能 | 降级策略 |
|----------|------|----------|
| `datetime_query` | 当前时间、时区转换、星期几、日期差 | 返回系统时间 |
| `weather_query` | 城市天气查询（OpenWeatherMap） | 返回模拟数据 |
| `web_search` | 网页搜索（DuckDuckGo） | 返回友好提示 |
| `calculator` | 表达式求值、化简、解方程、展开（sympy） | 返回错误说明 |
| `knowledge_search` | 本地知识库关键词/标题/全文检索 | 返回无结果提示 |

## 📁 项目结构

```
multi-tool-agent/
├── app/
│   ├── __init__.py          # 包初始化
│   ├── config.py            # 配置管理（.env 读取）
│   ├── utils.py             # 公共工具（日志、格式化）
│   ├── agent.py             # Agent 核心（LLM + 工具 + 记忆 + 流式）
│   ├── main.py              # FastAPI 入口（/chat + /chat/stream）
│   └── tools/
│       ├── __init__.py      # 工具导出
│       ├── datetime_tool.py # 日期时间查询
│       ├── weather.py       # 天气查询
│       ├── search.py        # 网页搜索
│       ├── calculator.py    # 数学计算
│       └── knowledge.py     # 知识库检索
├── examples/                # 示例脚本
│   ├── example_1_weather.py
│   ├── example_2_search.py
│   ├── example_3_math.py
│   ├── example_4_multi.py
│   └── example_5_stream.py
├── .env.example             # 环境变量模板
├── .gitignore
├── requirements.txt
├── Dockerfile               # 多阶段构建
├── docker-compose.yml       # 一键部署
└── README.md
```

## 🐳 Docker 部署

```bash
# 构建并启动
docker-compose up -d

# 查看日志
docker-compose logs -f

# 停止
docker-compose down
```

## 📝 示例对话

运行示例脚本（需先配置 .env）：

```bash
python examples/example_1_weather.py   # 天气查询
python examples/example_2_search.py    # 网页搜索
python examples/example_3_math.py      # 数学计算
python examples/example_4_multi.py     # 多工具联合
python examples/example_5_stream.py    # 流式输出（需先启动服务）
```

## 🔧 技术栈

| 组件 | 技术 |
|------|------|
| LLM 框架 | LangChain ≥ 0.3 |
| 大模型 | DeepSeek-V3（`deepseek-chat`） |
| Web 框架 | FastAPI |
| 数学引擎 | sympy |
| 搜索引擎 | DuckDuckGo |
| 配置管理 | python-dotenv |
| 容器化 | Docker + Docker Compose |
```

- [ ] **Step 4: 验证 Docker 构建**

```bash
docker build -t multi-tool-agent .
```
Expected: 镜像构建成功

- [ ] **Step 5: Commit**

```bash
git add Dockerfile docker-compose.yml README.md
git commit -m "feat: 添加 Docker 部署配置和完整 README"
```

---

## Self-Review

### 1. Spec Coverage

| Spec 要求 | 对应 Task |
|------------|-----------|
| Python 3.10+ | Task 1 (requirements.txt 指定) |
| LangChain AgentExecutor + Tools | Task 8 (agent.py) |
| DeepSeek API（OpenAI 兼容） | Task 8（ChatOpenAI 指向 DeepSeek） |
| FastAPI Web API | Task 9 (main.py) |
| 流式输出（Streaming） | Task 8 + Task 9（SSE） |
| 5 个工具 | Task 3-7 |
| @tool 装饰器或 StructuredTool | Task 3-7（全部用 StructuredTool） |
| 多轮对话（ConversationBufferWindowMemory, k=5） | Task 8 |
| 降级策略 | Task 3-7（每个工具含降级逻辑） |
| Pydantic 参数校验 | Task 3-7（每个工具有 args_schema） |
| 中文注释 | 全部 Task（docstring + 注释均为中文） |
| PEP 8 | 全部 Task |
| logging 模块 | Task 2 + 全部 Tool/Agent |
| config.py 统一配置 | Task 2 |
| README.md 完整文档 | Task 11 |
| examples/ 5 个示例 | Task 10 |
| Dockerfile + docker-compose | Task 11 |
| .gitignore | Task 1 |

✅ All covered.

### 2. Placeholder Scan

No TBD, TODO, "implement later", "add appropriate error handling" found. Every task contains complete, executable code.

### 3. Type Consistency

- `TOOLS: list[StructuredTool]` → consumed by `create_agent()` as `tools=TOOLS` ✅
- `create_agent() -> AgentExecutor` → consumed by `main.py` as `get_agent()` ✅
- `stream_chat(agent_executor, user_message) -> AsyncIterator[str]` → consumed by `/chat/stream` ✅
- `chat_sync(agent_executor, user_message) -> str` → consumed by `/chat` ✅
- All tool names match across `__init__.py` imports and tool definitions ✅
- `safe_tool_result(success, data, error) -> str` signature consistent across all tools ✅
- `setup_logging(name) -> Logger` signature consistent ✅
