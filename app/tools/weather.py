"""
天气查询工具。
三级降级策略：和风天气（国内首选）→ OpenWeatherMap（备用）→ mock（兜底）。
"""

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool
import requests

from app.config import QWEATHER_API_KEY, OPENWEATHERMAP_API_KEY
from app.utils import setup_logging, safe_tool_result

logger = setup_logging(__name__)

# ─── API 端点 ────────────────────────────────────────────
QWEATHER_CITY_URL = "https://geoapi.qweather.com/v2/city/lookup"
QWEATHER_WEATHER_URL = "https://devapi.qweather.com/v7/weather/now"
OWM_API_URL = "https://api.openweathermap.org/data/2.5/weather"

# ─── 天气状况中英文映射（和风返回英文时的兜底） ──────────
WEATHER_TEXT_MAP = {
    "sunny": "晴", "clear": "晴", "cloudy": "多云", "overcast": "阴",
    "rain": "雨", "snow": "雪", "fog": "雾", "haze": "霾",
    "light rain": "小雨", "heavy rain": "大雨",
    "moderate rain": "中雨", "thunderstorm": "雷阵雨",
}


class WeatherInput(BaseModel):
    """天气查询参数。"""

    city: str = Field(
        description="城市名称（中文或英文），如 '北京'、'Shanghai'、'东京'",
    )


def _get_mock_weather(city: str) -> str:
    """返回模拟天气数据（最终兜底）。"""
    logger.info(f"使用 mock 天气数据，城市: {city}")
    return (
        f"[模拟] {city} 天气：\n"
        f"  天气状况：晴朗\n"
        f"  温度：22°C\n"
        f"  体感温度：20°C\n"
        f"  湿度：55%\n"
        f"  风速：3级\n"
        f"  气压：1013 hPa\n"
        f"  提示：当前使用模拟数据，配置和风天气 Key 可获取实时天气。"
    )


# ─── 和风天气（国内首选）─────────────────────────────────


def _qweather_city_lookup(city: str) -> str | None:
    """
    和风天气城市搜索，返回 location_id。
    失败返回 None。
    """
    try:
        resp = requests.get(
            QWEATHER_CITY_URL,
            params={"location": city, "key": QWEATHER_API_KEY},
            timeout=8,
        )
        data = resp.json()
        if data.get("code") == "200" and data.get("location"):
            loc = data["location"][0]
            logger.info(f"和风城市查询成功: {city} → {loc['name']} (id={loc['id']})")
            return loc["id"]
        logger.warning(f"和风城市查询无结果: {city}, code={data.get('code')}")
        return None
    except Exception as e:
        logger.warning(f"和风城市查询异常: {e}")
        return None


def _qweather_fetch(city: str) -> str | None:
    """
    通过和风天气 API 获取天气。
    成功返回格式化字符串，失败返回 None。
    """
    if not QWEATHER_API_KEY:
        return None

    location_id = _qweather_city_lookup(city)
    if not location_id:
        return None

    try:
        resp = requests.get(
            QWEATHER_WEATHER_URL,
            params={"location": location_id, "key": QWEATHER_API_KEY},
            timeout=8,
        )
        data = resp.json()
        if data.get("code") != "200" or not data.get("now"):
            logger.warning(f"和风天气查询失败: code={data.get('code')}")
            return None

        now = data["now"]
        text = now.get("text", "未知")
        # 如果返回英文，尝试转中文
        if text.lower() in WEATHER_TEXT_MAP:
            text = WEATHER_TEXT_MAP[text.lower()]

        return (
            f"{city} 实时天气（和风天气）：\n"
            f"  天气状况：{text}\n"
            f"  温度：{now.get('temp', 'N/A')}°C\n"
            f"  体感温度：{now.get('feelsLike', 'N/A')}°C\n"
            f"  湿度：{now.get('humidity', 'N/A')}%\n"
            f"  风向风力：{now.get('windDir', '')} {now.get('windScale', '')}级\n"
            f"  气压：{now.get('pressure', 'N/A')} hPa"
        )

    except Exception as e:
        logger.warning(f"和风天气查询异常: {e}")
        return None


# ─── OpenWeatherMap（备用）────────────────────────────────


def _owm_fetch(city: str) -> str | None:
    """
    通过 OpenWeatherMap API 获取天气。
    成功返回格式化字符串，失败返回 None。
    """
    if not OPENWEATHERMAP_API_KEY:
        return None

    try:
        resp = requests.get(
            OWM_API_URL,
            params={
                "q": city,
                "appid": OPENWEATHERMAP_API_KEY,
                "units": "metric",
                "lang": "zh_cn",
            },
            timeout=10,
        )
        resp.raise_for_status()
        data = resp.json()

        city_name = data.get("name", city)
        weather_desc = data["weather"][0]["description"]
        temp = data["main"]["temp"]
        feels_like = data["main"]["feels_like"]
        humidity = data["main"]["humidity"]
        wind_speed = data["wind"]["speed"]
        pressure = data["main"]["pressure"]

        return (
            f"{city_name} 实时天气（OpenWeather）：\n"
            f"  天气状况：{weather_desc}\n"
            f"  温度：{temp}°C\n"
            f"  体感温度：{feels_like}°C\n"
            f"  湿度：{humidity}%\n"
            f"  风速：{wind_speed} m/s\n"
            f"  气压：{pressure} hPa"
        )

    except requests.exceptions.HTTPError as e:
        code = e.response.status_code if e.response is not None else "?"
        logger.warning(f"OWM HTTP {code}: {e}")
        return None
    except Exception as e:
        logger.warning(f"OWM 异常: {e}")
        return None


# ─── 统一查询入口 ─────────────────────────────────────────


def _query_weather(city: str) -> str:
    """
    查询指定城市的天气信息（三级降级）。

    优先级: 和风天气 > OpenWeatherMap > mock 模拟数据

    Args:
        city: 城市名称。

    Returns:
        天气信息字符串。
    """
    if not city or not city.strip():
        return safe_tool_result(False, "请提供城市名称", "城市名称为空")

    city = city.strip()

    # ─── 第一级：和风天气 ────────────────────────────────
    result = _qweather_fetch(city)
    if result:
        return result

    # ─── 第二级：OpenWeatherMap ──────────────────────────
    result = _owm_fetch(city)
    if result:
        return result

    # ─── 第三级：mock 兜底 ───────────────────────────────
    logger.info(f"所有天气 API 均不可用，使用 mock 数据（城市: {city}）")
    return _get_mock_weather(city)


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
