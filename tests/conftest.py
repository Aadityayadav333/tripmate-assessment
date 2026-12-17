import os
import re
from itertools import count

os.environ.setdefault("WEATHER_USE_HISTORY", "false")  # offline tests use the built-in table

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from tripmate.agent.graph import TripMateAgent
from tripmate.config import Settings
from tripmate.rag.embeddings import HashingEmbedder
from tripmate.rag.ingest import load_chunks
from tripmate.rag.store import VectorStore
from tripmate.tools.destination_guide import DestinationGuide
from tripmate.tools.registry import build_tools

MONTH_RE = re.compile(r"\b(january|february|march|april|may|june|july|august|september|october|november|december)\b", re.I)
CITY_RE = re.compile(r"\b(tokyo|reykjavik|bangkok|barcelona|berlin)\b", re.I)
_ids = count(1)


class ScriptedLLM:
    """Test double for the LLM. It only exercises the graph/tool plumbing (routing, tool execution,
    trace, error paths) deterministically. REAL tool-selection quality is checked by the `live` tests."""

    def bind_tools(self, tools):
        return self

    def invoke(self, messages):
        msgs = [m for m in messages if not hasattr(m, "type") or m.type != "system"]
        last_ai_with_calls = next((i for i in range(len(msgs) - 1, -1, -1) if isinstance(msgs[i], AIMessage) and msgs[i].tool_calls), None)
        if last_ai_with_calls is not None:  # tool results are in -> synthesise the final answer from them
            results = [m.content for m in msgs[last_ai_with_calls + 1:] if isinstance(m, ToolMessage)]
            return AIMessage(content="Here is what I found: " + " | ".join(results))

        text = next(m.content for m in reversed(msgs) if isinstance(m, HumanMessage))
        city = (CITY_RE.search(text) or [None])[0]
        month = (MONTH_RE.search(text) or [None])[0]
        low = text.lower()

        def call(name, args):
            return {"name": name, "args": args, "id": f"call_{next(_ids)}"}

        if re.search(r"\b(book|flight|hotel|reserve)\b", low):
            return AIMessage(content="I can't book flights or hotels — I can only share destination information.")
        if "pack" in low and city and month:
            return AIMessage(content="", tool_calls=[
                call("search_destination_guide", {"query": text, "city": city, "reason": "packing tips"}),
                call("get_weather_forecast", {"city": city, "date_or_month": month, "reason": "season weather"}),
            ])
        if re.search(r"weather|temperature|rain", low) and city and month:
            return AIMessage(content="", tool_calls=[call("get_weather_forecast", {"city": city, "date_or_month": month})])
        if city:
            return AIMessage(content="", tool_calls=[call("search_destination_guide", {"query": text, "city": city})])
        return AIMessage(content="Which destination do you mean? I cover Tokyo, Reykjavik, Bangkok and Barcelona.")


@pytest.fixture(scope="session")
def settings():
    return Settings.from_env()


@pytest.fixture(scope="session")
def guide(settings):
    chunks = load_chunks(settings.data_dir)
    return DestinationGuide(VectorStore.build(chunks, HashingEmbedder()), top_k=3, min_score=0.12)


@pytest.fixture()
def agent(settings, guide):
    return TripMateAgent(ScriptedLLM(), build_tools(settings, guide), settings)
