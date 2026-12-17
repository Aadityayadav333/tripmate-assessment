"""Weather tool core: get_weather_forecast(city, date_or_month) -> dict.

Strategy (documented in README):
  * explicit date within the next ~15 days -> live Open-Meteo forecast (free, keyless)
  * a month / a date further out           -> average of the last 3 years for that month from the
    Open-Meteo historical archive (no API can honestly forecast months ahead)
  * any API failure                        -> built-in climate table, flagged in `source` and `note`.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from datetime import date, timedelta

import requests

from tripmate.destinations import resolve_destination, supported_cities
from tripmate.logging_setup import log_event

logger = logging.getLogger("tripmate.tools.weather")

OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"
ARCHIVE_URL = "https://archive-api.open-meteo.com/v1/archive"
HISTORY_YEARS = 3
FORECAST_HORIZON_DAYS = 15

MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september", "october", "november", "december"]

# month -> (min_c, max_c, conditions, precipitation)   Approximate long-term averages.
CLIMATE: dict[str, dict[int, tuple[int, int, str, str]]] = {
    "tokyo": {
        1: (2, 10, "cold and dry, mostly sunny", "low"), 2: (3, 11, "cold and dry", "low"),
        3: (6, 14, "cool, early cherry blossoms", "moderate"), 4: (11, 19, "mild, cherry blossom season", "moderate"),
        5: (16, 24, "warm and pleasant", "moderate"), 6: (19, 26, "warm, humid, rainy season", "high"),
        7: (23, 30, "hot and humid", "moderate"), 8: (24, 31, "hot and humid, typhoon risk", "moderate"),
        9: (21, 27, "warm, typhoon season", "high"), 10: (15, 21, "mild, autumn colours, some typhoon risk", "moderate"),
        11: (9, 17, "cool and clear, autumn foliage", "low"), 12: (4, 12, "cool and dry", "low"),
    },
    "reykjavik": {
        1: (-2, 3, "cold, dark, windy, occasional snow", "moderate"), 2: (-1, 4, "cold, windy, snow possible", "moderate"),
        3: (-1, 5, "cold and changeable, snow or rain", "moderate"), 4: (1, 7, "cool and changeable", "moderate"),
        5: (4, 10, "cool, lengthening days", "low"), 6: (7, 13, "mild, near-midnight sun", "low"),
        7: (9, 15, "mild, midnight sun", "moderate"), 8: (8, 14, "mild, changeable", "moderate"),
        9: (5, 10, "cool, windy, rain", "high"), 10: (2, 7, "cold, wet and windy", "high"),
        11: (-1, 4, "cold, dark, wet or snowy", "moderate"), 12: (-2, 3, "cold, very short days, snow possible", "moderate"),
    },
    "bangkok": {
        1: (22, 32, "warm and dry, comfortable", "low"), 2: (24, 33, "hot and dry", "low"),
        3: (26, 34, "hot and humid", "low"), 4: (27, 35, "very hot and humid", "moderate"),
        5: (26, 34, "hot, humid, start of rains", "high"), 6: (26, 33, "hot and humid, monsoon showers", "high"),
        7: (26, 32, "hot, monsoon showers", "high"), 8: (26, 32, "hot, monsoon showers", "high"),
        9: (25, 32, "hot, heaviest rains", "high"), 10: (25, 32, "hot, heavy rain bursts", "high"),
        11: (24, 32, "warm, drier, less humid", "low"), 12: (22, 31, "warm and dry, comfortable", "low"),
    },
    "barcelona": {
        1: (6, 14, "mild and cool, mostly sunny", "low"), 2: (7, 15, "mild and cool", "low"),
        3: (9, 17, "mild, occasional rain", "moderate"), 4: (11, 19, "mild and pleasant", "moderate"),
        5: (14, 22, "warm and pleasant", "moderate"), 6: (18, 26, "warm and sunny", "low"),
        7: (21, 29, "hot and sunny", "low"), 8: (22, 29, "hot, humid, crowded", "low"),
        9: (19, 26, "warm, some heavy storms", "moderate"), 10: (15, 22, "mild, wettest month", "high"),
        11: (10, 17, "cool, rain showers", "moderate"), 12: (7, 14, "cool and mild", "low"),
    },
}


@dataclass(frozen=True)
class When:
    month: int
    day: date | None  # set only when an exact date was given
    label: str


def parse_when(value: str) -> When:
    if not isinstance(value, str) or not value.strip():
        raise ValueError("date_or_month must be a non-empty string like 'December' or '2026-12-20'")
    text = value.strip()
    try:
        d = date.fromisoformat(text)
        return When(d.month, d, d.isoformat())
    except ValueError:
        pass
    m = re.fullmatch(r"(\d{4})-(\d{1,2})", text)
    if m and 1 <= int(m.group(2)) <= 12:
        return When(int(m.group(2)), None, text)
    lowered = text.lower()
    for i, name in enumerate(MONTHS, start=1):
        if re.search(rf"\b({name}|{name[:3]})\b", lowered):
            return When(i, None, name.title())
    raise ValueError(f"Could not understand '{value}'. Use a month name (e.g. 'March') or a date like '2026-03-14'.")


def _bucket(precip_mm: float) -> str:
    return "low" if precip_mm < 1 else "moderate" if precip_mm < 5 else "high"


def _code_to_text(code: int) -> str:
    if code == 0: return "clear sky"
    if code in (1, 2, 3): return "partly cloudy to overcast"
    if code in (45, 48): return "fog"
    if 51 <= code <= 57: return "drizzle"
    if 61 <= code <= 67: return "rain"
    if 71 <= code <= 77 or code in (85, 86): return "snow"
    if 80 <= code <= 82: return "rain showers"
    if code >= 95: return "thunderstorms"
    return "mixed conditions"


def _climate_result(dest_key: str, city: str, when: When, source: str, note: str) -> dict:
    tmin, tmax, cond, precip = CLIMATE[dest_key][when.month]
    return {
        "city": city, "period": when.label, "source": source,
        "conditions": cond, "temp_range_c": [tmin, tmax], "precipitation": precip, "note": note,
    }


def _describe(tmax_mean: float, wet_pct: int) -> str:
    word = "very cold" if tmax_mean < 5 else "cold" if tmax_mean < 12 else "cool" if tmax_mean < 18 else "mild" if tmax_mean < 24 else "warm" if tmax_mean < 30 else "hot"
    return f"typically {word}, rain on about {wet_pct}% of days"


def _historical_month(dest, when: When, *, timeout_s: float, http_get, today: date) -> dict:
    """Average the same calendar month over the last HISTORY_YEARS full years (Open-Meteo archive)."""
    last = today.year - 1
    resp = http_get(
        ARCHIVE_URL,
        params={
            "latitude": dest.lat, "longitude": dest.lon,
            "start_date": f"{last - HISTORY_YEARS + 1}-01-01", "end_date": f"{last}-12-31",
            "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum", "timezone": "auto",
        },
        timeout=timeout_s,
    )
    resp.raise_for_status()
    d = resp.json()["daily"]
    rows = [
        (mx, mn, p)
        for t, mx, mn, p in zip(d["time"], d["temperature_2m_max"], d["temperature_2m_min"], d["precipitation_sum"])
        if int(t[5:7]) == when.month and None not in (mx, mn, p)
    ]
    if len(rows) < 20:
        raise ValueError("not enough historical data returned by Open-Meteo")
    n = len(rows)
    tmax, tmin = sum(r[0] for r in rows) / n, sum(r[1] for r in rows) / n
    mean_precip = sum(r[2] for r in rows) / n
    wet_pct = round(100 * sum(1 for r in rows if r[2] >= 1) / n)
    bucket = "low" if mean_precip < 1.5 else "moderate" if mean_precip < 4 else "high"
    return {
        "city": dest.city, "period": when.label, "source": "open-meteo-historical-average",
        "conditions": _describe(tmax, wet_pct), "temp_range_c": [round(tmin), round(tmax)], "precipitation": bucket,
        "note": f"Average for this month over {last - HISTORY_YEARS + 1}-{last} (Open-Meteo historical data); typical conditions, not a day-specific forecast.",
    }


def get_weather_forecast(
    city: str,
    date_or_month: str,
    *,
    timeout_s: float = 8.0,
    http_get=requests.get,
    today: date | None = None,
    use_history: bool = True,
) -> dict:
    """Return {city, period, source, conditions, temp_range_c:[min,max], precipitation, note} or {error, message}."""
    dest = resolve_destination(city) if isinstance(city, str) else None
    if dest is None:
        return {"error": "unsupported_city", "message": f"No weather data for '{city}'.", "supported_cities": supported_cities()}
    try:
        when = parse_when(date_or_month)
    except ValueError as exc:
        return {"error": "invalid_date", "message": str(exc)}

    today = today or date.today()
    use_live = when.day is not None and today <= when.day <= today + timedelta(days=FORECAST_HORIZON_DAYS)

    if not use_live:
        table_note = "Typical climate for this month (built-in long-term averages), not a day-specific forecast."
        if not use_history:
            return _climate_result(dest.key, dest.city, when, "climate-normals", table_note)
        try:
            result = _historical_month(dest, when, timeout_s=timeout_s, http_get=http_get, today=today)
            log_event(logger, "weather_history_ok", city=dest.city, period=when.label)
            return result
        except Exception as exc:
            log_event(logger, "weather_history_failed_fallback", level=logging.WARNING, city=dest.city, period=when.label, error=repr(exc))
            return _climate_result(dest.key, dest.city, when, "climate-normals-fallback",
                                   f"Historical API unavailable ({type(exc).__name__}); {table_note}")

    try:
        resp = http_get(
            OPEN_METEO_URL,
            params={
                "latitude": dest.lat, "longitude": dest.lon,
                "daily": "temperature_2m_max,temperature_2m_min,precipitation_sum,weather_code",
                "start_date": when.day.isoformat(), "end_date": when.day.isoformat(), "timezone": "auto",
            },
            timeout=timeout_s,
        )
        resp.raise_for_status()
        daily = resp.json()["daily"]
        tmax, tmin = daily["temperature_2m_max"][0], daily["temperature_2m_min"][0]
        precip, code = daily["precipitation_sum"][0], daily["weather_code"][0]
        if None in (tmax, tmin, precip, code):
            raise ValueError("incomplete data returned by Open-Meteo")
        log_event(logger, "weather_live_ok", city=dest.city, date=when.label)
        return {
            "city": dest.city, "period": when.label, "source": "open-meteo-forecast",
            "conditions": _code_to_text(int(code)), "temp_range_c": [round(tmin), round(tmax)],
            "precipitation": _bucket(float(precip)), "note": "Live day-specific forecast from Open-Meteo.",
        }
    except Exception as exc:  # network error, timeout, bad JSON, missing fields
        log_event(logger, "weather_live_failed_fallback", level=logging.WARNING, city=dest.city, date=when.label, error=repr(exc))
        return _climate_result(
            dest.key, dest.city, when, "climate-normals-fallback",
            f"Live forecast unavailable ({type(exc).__name__}); showing typical climate for this month instead.",
        )
