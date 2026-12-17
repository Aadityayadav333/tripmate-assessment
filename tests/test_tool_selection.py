"""Tool-selection tests.
 * Offline tests use ScriptedLLM (verifies routing + plumbing for single / multi / no-tool paths).
 * `live` tests call the real Groq model and assert which tools IT chose (run: pytest -m live)."""
import os

import pytest

from tripmate.agent.graph import TripMateAgent, create_llm
from tripmate.tools.registry import build_tools


@pytest.mark.parametrize(
    "query, expected",
    [
        ("Do I need a visa for Tokyo?", ["search_destination_guide"]),
        ("What's the weather like in Bangkok in July?", ["get_weather_forecast"]),
        ("What should I pack for Reykjavik in December?", ["search_destination_guide", "get_weather_forecast"]),
        ("Can you book my flight to Barcelona?", []),
        ("hello there", []),
    ],
)
def test_offline_tool_routing(agent, query, expected):
    assert sorted(agent.run(query).tools_used) == sorted(expected)


def test_out_of_scope_makes_no_tool_call_and_admits_it(agent):
    r = agent.run("Can you book my flight to Tokyo?")
    assert r.tools_used == [] and "can't book" in r.answer.lower()


def test_unknown_destination_is_reported_not_fabricated(agent):
    r = agent.run("Tell me about visas for Berlin")
    assert r.tool_calls[0]["ok"] is True  # tool returned NO_DATA text, not an exception
    assert "NO_DATA" in r.answer


# ---------------- live (real LLM) ----------------
live = pytest.mark.skipif(not os.getenv("GROQ_API_KEY"), reason="GROQ_API_KEY not set")


@pytest.fixture()
def live_agent(settings, guide):
    return TripMateAgent(create_llm(settings), build_tools(settings, guide), settings)


@live
@pytest.mark.live
@pytest.mark.parametrize(
    "query, expected",
    [
        ("Do I need a visa for Tokyo as a US citizen?", {"search_destination_guide"}),
        ("How warm is Bangkok in July?", {"get_weather_forecast"}),
        ("What should I pack for Reykjavik in December?", {"search_destination_guide", "get_weather_forecast"}),
        ("Please book me a flight to Barcelona", set()),
        ("What is the capital of France?", set()),
    ],
)
def test_live_tool_selection(live_agent, query, expected):
    assert set(live_agent.run(query).tools_used) == expected
