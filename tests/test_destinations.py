import pytest

from tripmate.destinations import resolve_destination
from tripmate.tools.weather import get_weather_forecast


@pytest.mark.parametrize("typo, key", [("Reykjavil", "reykjavik"), ("reykjvik", "reykjavik"), ("Bangkock", "bangkok"), ("barcelon", "barcelona"), ("Tokio", "tokyo"), ("Iceland", "reykjavik")])
def test_typos_and_country_names_resolve(typo, key):
    assert resolve_destination(typo).key == key


@pytest.mark.parametrize("other", ["Kyoto", "Osaka", "Berlin", "Bangalore", "Bangor", "Madrid", "Paris", "xx", ""])
def test_other_cities_are_not_matched(other):
    assert resolve_destination(other) is None


def test_weather_tool_accepts_a_typo_and_returns_canonical_city():
    r = get_weather_forecast("Reykjavil", "December", use_history=False)
    assert r["city"] == "Reykjavik" and "error" not in r