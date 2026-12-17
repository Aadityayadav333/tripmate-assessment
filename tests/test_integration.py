import json


def test_full_multi_tool_flow_end_to_end(agent):
    """query -> LLM picks BOTH tools -> RAG + weather run -> results fed back -> single synthesised answer."""
    r = agent.run("What should I pack for Reykjavik in December?")

    assert r.error is None
    assert r.tools_used == ["search_destination_guide", "get_weather_forecast"]

    guide_res, weather_res = (e["result"] for e in r.tool_calls)
    assert any("Packing Tips" in chunk and "waterproof" in chunk for chunk in guide_res)  # real RAG over the data pack
    assert weather_res["temp_range_c"] == [-2, 3]                                       # real weather tool output

    # tool outputs actually reached the final answer, and the trace has decision -> tools -> answer
    assert "waterproof" in r.answer and "-2" in r.answer
    kinds = [e["type"] for e in r.trace]
    assert kinds == ["llm_decision", "tool_result", "tool_result", "llm_decision", "final_answer"]
    json.dumps(r.trace)  # trace must be JSON-serialisable (it is returned by the API)


def test_tool_failure_is_handled(agent):
    r = agent.run("What's the weather in Tokyo in blursday?")  # ScriptedLLM won't find a month -> no weather call
    assert r.error is None


def test_invalid_input_never_reaches_llm(agent):
    for bad in ["", "   ", None, "y" * 1001]:
        r = agent.run(bad)
        assert r.error == "invalid_input" and r.trace == []


def test_llm_failure_degrades_gracefully(settings, guide):
    from tripmate.agent.graph import TripMateAgent
    from tripmate.tools.registry import build_tools

    class DownLLM:
        def bind_tools(self, tools): return self
        def invoke(self, messages): raise ConnectionError("groq down")

    r = TripMateAgent(DownLLM(), build_tools(settings, guide), settings).run("visa for Tokyo?")
    assert r.error == "llm_unavailable" and "couldn't reach" in r.answer


def test_iteration_cap_prevents_infinite_tool_loops(settings, guide):
    from langchain_core.messages import AIMessage
    from tripmate.agent.graph import TripMateAgent
    from tripmate.tools.registry import build_tools

    class LoopLLM:
        def bind_tools(self, tools): return self
        def invoke(self, messages):
            return AIMessage(content="", tool_calls=[{"name": "get_weather_forecast", "args": {"city": "Tokyo", "date_or_month": "May"}, "id": "c1"}])

    r = TripMateAgent(LoopLLM(), build_tools(settings, guide), settings).run("loop forever")
    assert r.error == "iteration_limit"


def test_hallucinated_tool_name_is_contained(settings, guide):
    from langchain_core.messages import AIMessage
    from tripmate.agent.graph import TripMateAgent
    from tripmate.tools.registry import build_tools

    class BadToolLLM:
        n = 0
        def bind_tools(self, tools): return self
        def invoke(self, messages):
            self.n += 1
            if self.n == 1:
                return AIMessage(content="", tool_calls=[{"name": "book_flight", "args": {}, "id": "c9"}])
            return AIMessage(content="I can't book flights.")

    r = TripMateAgent(BadToolLLM(), build_tools(settings, guide), settings).run("book a flight")
    assert r.tool_calls[0]["ok"] is False and "unknown tool" in r.tool_calls[0]["result"]["message"]
    assert "can't" in r.answer


def test_bad_tool_arguments_are_contained(settings, guide):
    from langchain_core.messages import AIMessage
    from tripmate.agent.graph import TripMateAgent
    from tripmate.tools.registry import build_tools

    class BadArgsLLM:
        n = 0
        def bind_tools(self, tools): return self
        def invoke(self, messages):
            self.n += 1
            if self.n == 1:
                return AIMessage(content="", tool_calls=[{"name": "get_weather_forecast", "args": {"city": "Tokyo"}, "id": "c2"}])
            return AIMessage(content="Which month are you travelling?")

    r = TripMateAgent(BadArgsLLM(), build_tools(settings, guide), settings).run("weather in Tokyo")
    assert r.tool_calls[0]["ok"] is False and r.answer.startswith("Which month")
