from datetime import date

import pytest

from tripmate.tools.weather import get_weather_forecast, parse_when

TODAY = date(2026, 12, 16)


def test_month_uses_climate_normals():
    r = get_weather_forecast("Reykjavik", "December", today=TODAY, use_history=False)
    assert r["source"] == "climate-normals"
    assert r["temp_range_c"] == [-2, 3] and r["city"] == "Reykjavik"
    assert set(r) >= {"conditions", "temp_range_c", "precipitation", "period", "note"}


def test_abbreviated_and_case_insensitive_month():
    assert get_weather_forecast("bangkok", "jul", today=TODAY, use_history=False)["period"] == "July"


def test_far_future_date_uses_climate_normals():
    assert get_weather_forecast("Tokyo", "2027-04-02", today=TODAY, use_history=False)["source"] == "climate-normals"


def test_unsupported_city():
    r = get_weather_forecast("Berlin", "May", today=TODAY, use_history=False)
    assert r["error"] == "unsupported_city" and "Tokyo" in r["supported_cities"]


@pytest.mark.parametrize("bad", ["", "someday", "2026-13-45", "   "])
def test_invalid_date(bad):
    assert get_weather_forecast("Tokyo", bad, today=TODAY, use_history=False)["error"] == "invalid_date"


def test_parse_when_variants():
    assert parse_when("2026-12-20").day == date(2026, 12, 20)
    assert parse_when("2026-03").month == 3
    assert parse_when("early March please").month == 3


class _Resp:
    def __init__(self, payload, status=200):
        self.payload, self.status = payload, status
    def raise_for_status(self):
        if self.status >= 400:
            raise RuntimeError(f"HTTP {self.status}")
    def json(self):
        return self.payload


def test_live_forecast_success():
    payload = {"daily": {"temperature_2m_max": [8.4], "temperature_2m_min": [1.2], "precipitation_sum": [6.0], "weather_code": [73]}}
    r = get_weather_forecast("Reykjavik", "2026-12-20", today=TODAY, use_history=False, http_get=lambda *a, **k: _Resp(payload))
    assert r["source"] == "open-meteo-forecast" and r["temp_range_c"] == [1, 8]
    assert r["conditions"] == "snow" and r["precipitation"] == "high"


def test_api_timeout_falls_back_to_climate():
    def boom(*a, **k):
        raise TimeoutError("timed out")
    r = get_weather_forecast("Tokyo", "2026-12-20", today=TODAY, use_history=False, http_get=boom)
    assert r["source"] == "climate-normals-fallback" and "TimeoutError" in r["note"] and "error" not in r


def test_incomplete_api_data_falls_back():
    payload = {"daily": {"temperature_2m_max": [None], "temperature_2m_min": [None], "precipitation_sum": [None], "weather_code": [None]}}
    r = get_weather_forecast("Tokyo", "2026-12-20", today=TODAY, use_history=False, http_get=lambda *a, **k: _Resp(payload))
    assert r["source"] == "climate-normals-fallback"


def _history_payload(tmax=3.0, tmin=-2.0, wet_every=2):
    times, mx, mn, pr = [], [], [], []
    for year in (2023, 2024, 2025):
        for day in range(1, 32):
            times.append(f"{year}-12-{day:02d}"); mx.append(tmax); mn.append(tmin); pr.append(4.0 if day % wet_every == 0 else 0.0)
        times.append(f"{year}-07-01"); mx.append(15.0); mn.append(9.0); pr.append(0.0)  # other months must be ignored
    return {"daily": {"time": times, "temperature_2m_max": mx, "temperature_2m_min": mn, "precipitation_sum": pr}}


def test_month_uses_historical_api_average():
    r = get_weather_forecast("Reykjavik", "December", today=TODAY, http_get=lambda *a, **k: _Resp(_history_payload()))
    assert r["source"] == "open-meteo-historical-average"
    assert r["temp_range_c"] == [-2, 3] and r["precipitation"] == "moderate"
    assert "2023-2025" in r["note"] and "typically very cold" in r["conditions"]


def test_historical_api_failure_falls_back_to_table():
    def boom(*a, **k):
        raise ConnectionError("no network")
    r = get_weather_forecast("Reykjavik", "December", today=TODAY, http_get=boom)
    assert r["source"] == "climate-normals-fallback" and "ConnectionError" in r["note"] and r["temp_range_c"] == [-2, 3]


def test_historical_api_too_little_data_falls_back():
    r = get_weather_forecast("Tokyo", "May", today=TODAY, http_get=lambda *a, **k: _Resp(_history_payload()))  # payload has only Dec rows
    assert r["source"] == "climate-normals-fallback"
