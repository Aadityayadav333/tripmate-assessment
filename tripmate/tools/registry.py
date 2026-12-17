"""LangChain tool definitions — the exact names/descriptions/schemas the LLM sees."""
from __future__ import annotations

import logging
from typing import Literal, Optional

from langchain_core.tools import StructuredTool
from pydantic import BaseModel, Field

from tripmate.config import Settings
from tripmate.logging_setup import log_event
from tripmate.tools.destination_guide import DestinationGuide
from tripmate.tools.weather import get_weather_forecast

logger = logging.getLogger("tripmate.tools")

REASON_DESC = "One short sentence (max 15 words): why you are calling this tool."


class GuideInput(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=500,
        description="The traveller's question or topic in natural language, e.g. 'visa requirements' or 'what to pack for winter'. "
        "When comparing several cities, name all of them here.",
    )
    city: Optional[str] = Field(
        default=None,
        max_length=60,
        description="The single destination city the question is about (e.g. 'Tokyo'). Always set it when the user names one city, "
        "even an unsupported one. Leave empty only when comparing several cities.",
    )
    topic: Optional[Literal["visa", "best_time", "customs", "packing", "safety"]] = Field(
        default=None,
        description="Set ONLY when the question is clearly about one topic: visa (entry/visa rules), best_time (when to go, seasons), "
        "customs (etiquette, tipping), packing (what to bring), safety (safety, health, tap water). Leave empty for broad questions.",
    )
    reason: str = Field(default="", max_length=200, description=REASON_DESC)


class WeatherInput(BaseModel):
    city: str = Field(min_length=1, max_length=60, description="Destination city, e.g. 'Reykjavik'. One city per call.")
    date_or_month: str = Field(
        min_length=1,
        max_length=40,
        description="A month name ('December') or an ISO date ('2026-12-20'). Resolve 'this month', 'next month' or 'tomorrow' "
        "from today's date before calling.",
    )
    reason: str = Field(default="", max_length=200, description=REASON_DESC)


GUIDE_DESCRIPTION = (
    "Search the TripMate destination guides (Tokyo, Reykjavik, Bangkok, Barcelona only). "
    "Covers five topics per city: visa/entry, best time to visit, local customs, packing tips, safety & health. "
    "Returns text passages labelled with city and section, or a 'NO_DATA' message if the city or topic is not covered. "
    "Use for any question on those topics. Does NOT contain weather numbers, links, contacts, prices or booking."
)
WEATHER_DESCRIPTION = (
    "Get weather for one supported city (Tokyo, Reykjavik, Bangkok, Barcelona) for a month or a specific date. "
    "Returns conditions, temperature range in Celsius, precipitation level, and a 'source' field saying whether it is a live "
    "day-specific forecast or typical conditions for that month. "
    "Use for any weather/temperature/rain question, and for packing questions (together with the destination guide)."
)


def build_tools(settings: Settings, guide: DestinationGuide) -> list[StructuredTool]:
    def search_destination_guide(query: str, city: Optional[str] = None, topic: Optional[str] = None, reason: str = "") -> list[str] | dict:
        try:
            return guide.search(query, city, topic)
        except Exception as exc:  # tool errors become structured results the LLM can explain
            log_event(logger, "tool_error", level=logging.ERROR, tool="search_destination_guide", error=repr(exc))
            return {"error": "tool_failure", "message": f"destination guide search failed: {exc}"}

    def get_weather(city: str, date_or_month: str, reason: str = "") -> dict:
        try:
            return get_weather_forecast(
                city,
                date_or_month,
                timeout_s=settings.weather_timeout_s,
                use_history=settings.weather_use_history,
            )
        except Exception as exc:
            log_event(logger, "tool_error", level=logging.ERROR, tool="get_weather_forecast", error=repr(exc))
            return {"error": "tool_failure", "message": f"weather lookup failed: {exc}"}

    return [
        StructuredTool.from_function(search_destination_guide, name="search_destination_guide", description=GUIDE_DESCRIPTION, args_schema=GuideInput),
        StructuredTool.from_function(get_weather, name="get_weather_forecast", description=WEATHER_DESCRIPTION, args_schema=WeatherInput),
    ]


if __name__ == "__main__":  # python -m tripmate.tools.registry  -> prints the schemas shown to the LLM
    import json

    from langchain_core.utils.function_calling import convert_to_openai_tool

    from tripmate.rag.embeddings import HashingEmbedder
    from tripmate.rag.ingest import load_chunks
    from tripmate.rag.store import VectorStore

    s = Settings.from_env()
    g = DestinationGuide(VectorStore.build(load_chunks(s.data_dir), HashingEmbedder()))
    print(json.dumps([convert_to_openai_tool(t) for t in build_tools(s, g)], indent=2))