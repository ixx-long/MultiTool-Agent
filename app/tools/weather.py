"""
天气查询工具。
数据源：wttr.in（全球免费，无需Key） + mock（兜底）。
和风天气/OpenWeatherMap 作为可选增强源。
"""

from pydantic import BaseModel, Field
from langchain_core.tools import StructuredTool
import requests

from app.config import QWEATHER_API_KEY, OPENWEATHERMAP_API_KEY
from app.utils import setup_logging, safe_tool_result

logger = setup_logging(__name__)

# ─── API 端点 ────────────────────────────────────────────
WTTR_URL = "https://wttr.in/{city}?format=j1"
QWEATHER_CITY_URL = "https://geoapi.qweather.com/v2/city/lookup"
QWEATHER_WEATHER_URL = "https://devapi.qweather.com/v7/weather/now"
OWM_API_URL = "https://api.openweathermap.org/data/2.5/weather"


class WeatherInput(BaseModel):
    """天气查询参数。"""
    city: str = Field(
        description="城市名称（中文或英文），如 '北京'、'Shanghai'、'Tokyo'",
    )


# ─── wttr.in（主力，全球免费无需 Key）─────────────────────


def _wttr_fetch(city: str) -> str | None:
    """
    通过 wttr.in 获取天气（免费、无需 Key、支持中文城市名）。
    成功返回格式化字符串，失败返回 None。
    """
    try:
        resp = requests.get(WTTR_URL.format(city=city), timeout=10)
        resp.raise_for_status()
        data = resp.json()
        current = data["current_condition"][0]

        desc = current["weatherDesc"][0]["value"]
        temp = current["temp_C"]
        feels = current["FeelsLikeC"]
        humidity = current["humidity"]
        wind = current["windspeedKmph"]
        pressure = current["pressure"]

        # 获取城市名（wttr 返回的可能更准确）
        area = data.get("nearest_area", [{}])[0]
        city_display = area.get("areaName", [{}])[0].get("value", city)
        country = area.get("country", [{}])[0].get("value", "")

        location = f"{city_display}（{country}）" if country else city_display

        return (
            f"{location} 实时天气：\n"
            f"  天气状况：{desc}\n"
            f"  温度：{temp}°C\n"
            f"  体感温度：{feels}°C\n"
            f"  湿度：{humidity}%\n"
            f"  风速：{wind} km/h\n"
            f"  气压：{pressure} hPa"
        )

    except Exception as e:
        logger.warning(f"wttr.in 查询失败: {e}")
        return None


# ─── 和风天气（增强源，需配置 Key）────────────────────────


def _qweather_city_lookup(city: str) -> str | None:
    """和风城市搜索 → location_id。"""
    if not QWEATHER_API_KEY:
        return None
    try:
        resp = requests.get(
            QWEATHER_CITY_URL,
            params={"location": city, "key": QWEATHER_API_KEY},
            timeout=8,
        )
        data = resp.json()
        if data.get("code") == "200" and data.get("location"):
            loc = data["location"][0]
            logger.info(f"和风城市查询: {city} → {loc['id']}")
            return loc["id"]
        logger.warning(f"和风城市查询失败: code={data.get('code')}")
        return None
    except Exception as e:
        logger.warning(f"和风城市查询异常: {e}")
        return None


def _qweather_fetch(city: str) -> str | None:
    """通过和风天气 API 获取天气。"""
    lid = _qweather_city_lookup(city)
    if not lid:
        return None
    try:
        resp = requests.get(
            QWEATHER_WEATHER_URL,
            params={"location": lid, "key": QWEATHER_API_KEY},
            timeout=8,
        )
        data = resp.json()
        if data.get("code") != "200" or not data.get("now"):
            return None
        now = data["now"]
        return (
            f"{city} 实时天气（和风天气）：\n"
            f"  天气状况：{now.get('text', 'N/A')}\n"
            f"  温度：{now.get('temp', 'N/A')}°C\n"
            f"  体感温度：{now.get('feelsLike', 'N/A')}°C\n"
            f"  湿度：{now.get('humidity', 'N/A')}%\n"
            f"  风向风力：{now.get('windDir', '')} {now.get('windScale', '')}级\n"
            f"  气压：{now.get('pressure', 'N/A')} hPa"
        )
    except Exception as e:
        logger.warning(f"和风天气查询异常: {e}")
        return None


# ─── OpenWeatherMap（备用，需翻墙）────────────────────────


def _owm_fetch(city: str) -> str | None:
    """通过 OWM API 获取天气。"""
    if not OPENWEATHERMAP_API_KEY:
        return None
    try:
        resp = requests.get(
            OWM_API_URL,
            params={"q": city, "appid": OPENWEATHERMAP_API_KEY, "units": "metric", "lang": "zh_cn"},
            timeout=10,
        )
        resp.raise_for_status()
        d = resp.json()
        return (
            f"{d.get('name', city)} 实时天气（OpenWeather）：\n"
            f"  天气状况：{d['weather'][0]['description']}\n"
            f"  温度：{d['main']['temp']}°C\n"
            f"  体感温度：{d['main']['feels_like']}°C\n"
            f"  湿度：{d['main']['humidity']}%\n"
            f"  风速：{d['wind']['speed']} m/s\n"
            f"  气压：{d['main']['pressure']} hPa"
        )
    except Exception as e:
        logger.warning(f"OWM 异常: {e}")
        return None


# ─── Mock 兜底 ─────────────────────────────────────────────


def _get_mock_weather(city: str) -> str:
    """模拟数据（最终兜底）。"""
    logger.info(f"所有天气源不可用，使用 mock: {city}")
    return (
        f"[模拟] {city} 天气：\n"
        f"  天气状况：晴朗\n"
        f"  温度：22°C\n"
        f"  体感温度：20°C\n"
        f"  湿度：55%\n"
        f"  风速：3.5 m/s\n"
        f"  气压：1013 hPa\n"
        f"  提示：当前为模拟数据，联网后将自动获取真实天气。"
    )


# ─── 统一入口（四级降级）─────────────────────────────────


def _query_weather(city: str) -> str:
    """
    查询天气（四级降级）。

    优先级: wttr.in > 和风 > OpenWeatherMap > mock

    Args:
        city: 城市名称（中文或英文均可）。

    Returns:
        天气信息字符串。
    """
    if not city or not city.strip():
        return safe_tool_result(False, "请提供城市名称", "城市名称为空")

    city = city.strip()

    # ① wttr.in — 全球免费，无需 Key
    result = _wttr_fetch(city)
    if result:
        return result

    # ② 和风天气（需有效订阅）
    result = _qweather_fetch(city)
    if result:
        return result

    # ③ OpenWeatherMap（需 Key + 翻墙）
    result = _owm_fetch(city)
    if result:
        return result

    # ④ mock 兜底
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
