import pytest

from app import create_app
from tripmate.guards import InvalidInput, validate_query


def test_validate_query_ok_and_cleaning():
    assert validate_query("  hi\x00 there ") == "hi there"


@pytest.mark.parametrize("bad", ["", "  ", None, 123, "z" * 1001])
def test_validate_query_rejects(bad):
    with pytest.raises(InvalidInput):
        validate_query(bad)


def test_flask_chat_ok(agent):
    c = create_app(agent).test_client()
    r = c.post("/chat", json={"query": "What should I pack for Tokyo in April?"})
    assert r.status_code == 200
    body = r.get_json()
    assert body["tools_used"] == ["search_destination_guide", "get_weather_forecast"] and body["answer"]


def test_flask_validation(agent):
    c = create_app(agent).test_client()
    assert c.post("/chat", json={"query": ""}).status_code == 400
    assert c.post("/chat", json={"nope": 1}).status_code == 400
    assert c.post("/chat", data="not json").status_code == 400
    assert c.get("/health").get_json() == {"status": "ok"}


def test_chat_ui_is_served(agent):
    r = create_app(agent).test_client().get("/")
    assert r.status_code == 200 and b"TripMate" in r.data
