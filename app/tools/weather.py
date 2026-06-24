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
    """天气查询参数。"""

    city: str = Field(
        description="城市名称（中文或英文），如 '北京'、'Beijing'、'Tokyo'",
    )


def _get_mock_weather(city: str) -> str:
    """返回模拟天气数据（API 不可用时的降级策略）。"""
    logger.info(f"使用 mock 天气数据，城市: {city}")
    return (
        f"[模拟] {city} 天气：\n"
        f"  天气状况：晴朗\n"
        f"  温度：22°C\n"
        f"  体感温度：20°C\n"
        f"  湿度：55%\n"
        f"  风速：3.5 m/s\n"
        f"  气压：1013 hPa\n"
        f"  提示：当前使用模拟数据，配置 OpenWeatherMap API Key 可获取实时天气。"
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
            f"{city_name} 实时天气：\n"
            f"  天气状况：{weather_desc}\n"
            f"  温度：{temp}°C\n"
            f"  体感温度：{feels_like}°C\n"
            f"  湿度：{humidity}%\n"
            f"  风速：{wind_speed} m/s\n"
            f"  气压：{pressure} hPa"
        )

    except requests.exceptions.HTTPError as e:
        status_code = e.response.status_code if e.response is not None else "unknown"
        logger.warning(f"OpenWeatherMap API HTTP 错误: {status_code}, city={city}")
        if status_code == 404:
            return safe_tool_result(
                False,
                f"未找到城市 '{city}'，请检查城市名称拼写",
                f"HTTP 404: {e}",
            )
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
