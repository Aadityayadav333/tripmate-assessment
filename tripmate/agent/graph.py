"""Agent orchestration with LangGraph.

        START -> agent --(tool calls?)--> tools --> agent ... --> END
                    \\--(iteration cap)--> limit --> END

The LLM decides which tool(s) to call (native tool-calling). Every step is appended to
`state["trace"]` and logged as structured JSON.
"""
from __future__ import annotations
from datetime import date
import json
import logging
import operator
import time
from dataclasses import dataclass, field
from typing import Annotated, Any, TypedDict

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from tripmate.agent.prompts import build_system_prompt
from tripmate.config import Settings
from tripmate.guards import InvalidInput,validate_history, validate_query
from tripmate.logging_setup import log_event

logger = logging.getLogger("tripmate.agent")

LLM_UNAVAILABLE = "Sorry — I couldn't reach the language model just now. Please try again in a moment."
LOOP_LIMIT_MSG = "Sorry — I couldn't finish working out an answer within my step limit. Could you rephrase or simplify your question?"


class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    iterations: int
    trace: Annotated[list[dict], operator.add]


@dataclass
class AgentResult:
    answer: str
    trace: list[dict] = field(default_factory=list)
    error: str | None = None

    @property
    def tool_calls(self) -> list[dict]:
        return [e for e in self.trace if e["type"] == "tool_result"]

    @property
    def tools_used(self) -> list[str]:
        return [e["name"] for e in self.tool_calls]


def _to_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return " ".join(p.get("text", "") if isinstance(p, dict) else str(p) for p in content).strip()
    return str(content)


class TripMateAgent:
    def __init__(self, llm, tools: list, settings: Settings, today_fn=date.today):
        self.settings = settings
        self.today_fn = today_fn
        self.tools = {t.name: t for t in tools}
        self.llm = llm.bind_tools(tools)
        self.graph = self._build_graph()

    # ---- nodes -------------------------------------------------------
    def _agent_node(self, state: AgentState) -> dict:
        step = state["iterations"] + 1
        messages = [SystemMessage(content=build_system_prompt(self.today_fn())), *state["messages"]]
        response = None
        for attempt in (1, 2):  # one retry: the LLM occasionally emits a malformed tool call
            try:
                response = self.llm.invoke(messages)
                break
            except Exception as exc:
                log_event(logger, "llm_error", level=logging.WARNING, step=step, attempt=attempt, error=repr(exc))
        if response is None:
            event = {"step": step, "type": "error", "where": "llm", "message": "LLM call failed after retry"}
            return {"messages": [AIMessage(content=LLM_UNAVAILABLE)], "iterations": step, "trace": [event]}

        calls = [
            {"name": c["name"], "args": c["args"], "reason": (c["args"] or {}).get("reason", "")}
            for c in (response.tool_calls or [])
        ]
        event = {"step": step, "type": "llm_decision", "tool_calls": calls, "content": _to_text(response.content)}
        log_event(logger, "llm_decision", step=step, tool_calls=calls, content=event["content"][:300])
        return {"messages": [response], "iterations": step, "trace": [event]}

    def _tools_node(self, state: AgentState) -> dict:
        last = state["messages"][-1]
        out_messages, events = [], []
        for call in last.tool_calls:
            name, args = call["name"], call["args"]
            started = time.perf_counter()
            tool = self.tools.get(name)
            ok = True
            try:
                if tool is None:
                    raise KeyError(f"unknown tool '{name}'")
                result = tool.invoke(args)  # pydantic validates args against the schema here
            except Exception as exc:
                ok = False
                result = {"error": "tool_call_failed", "message": f"{type(exc).__name__}: {exc}"}
            ms = round((time.perf_counter() - started) * 1000, 1)
            if isinstance(result, dict) and "error" in result:
                ok = False
            event = {"type": "tool_result", "name": name, "args": args, "result": result, "ok": ok, "duration_ms": ms}
            events.append(event)
            log_event(logger, "tool_call", level=logging.INFO if ok else logging.WARNING,
                      tool=name, args=args, result=result, ok=ok, duration_ms=ms)
            out_messages.append(ToolMessage(content=json.dumps(result, ensure_ascii=False, default=str), tool_call_id=call["id"], name=name))
        return {"messages": out_messages, "trace": events}

    def _limit_node(self, state: AgentState) -> dict:
        log_event(logger, "iteration_limit_reached", level=logging.WARNING, limit=self.settings.max_iterations)
        event = {"type": "error", "where": "agent", "message": "iteration limit reached"}
        return {"messages": [AIMessage(content=LOOP_LIMIT_MSG)], "trace": [event]}

    def _route(self, state: AgentState) -> str:
        last = state["messages"][-1]
        if getattr(last, "tool_calls", None):
            return "limit" if state["iterations"] >= self.settings.max_iterations else "tools"
        return END

    def _build_graph(self):
        g = StateGraph(AgentState)
        g.add_node("agent", self._agent_node)
        g.add_node("tools", self._tools_node)
        g.add_node("limit", self._limit_node)
        g.add_edge(START, "agent")
        g.add_conditional_edges("agent", self._route, {"tools": "tools", "limit": "limit", END: END})
        g.add_edge("tools", "agent")
        g.add_edge("limit", END)
        return g.compile()

    # ---- public API --------------------------------------------------
    def run(self, query: str, history: list[dict] | None = None) -> AgentResult:
        try:
            clean = validate_query(query)
            past = validate_history(history)
        except InvalidInput as exc:
            log_event(logger, "invalid_input", level=logging.WARNING, error=str(exc))
            return AgentResult(answer=str(exc), error="invalid_input")

        log_event(logger, "user_query", query=clean, history_messages=len(past))
        prior = [
            HumanMessage(content=m["content"]) if m["role"] == "user"
            else AIMessage(content=m["content"])
            for m in past
        ]

        try:
            final = self.graph.invoke(
                {
                    "messages": [*prior, HumanMessage(content=clean)],
                    "iterations": 0,
                    "trace": []
                },
                config={"recursion_limit": 30}
            )
        except Exception as exc:
            log_event(logger, "agent_crash", level=logging.ERROR, error=repr(exc))
            return AgentResult(
                answer="Sorry — something went wrong while handling your request. Please try again.",
                error="agent_failure"
            )

        answer = _to_text(final["messages"][-1].content).strip() or "Sorry, I couldn't produce an answer."
        trace = final["trace"] + [{"type": "final_answer", "content": answer}]

        log_event(
            logger,
            "final_answer",
            answer=answer,
            tools_used=[e["name"] for e in trace if e["type"] == "tool_result"]
        )

        error = (
            "llm_unavailable" if answer == LLM_UNAVAILABLE
            else "iteration_limit" if answer == LOOP_LIMIT_MSG
            else None
        )
        return AgentResult(answer=answer, trace=trace, error=error)
    
def create_llm(settings: Settings):
    if not settings.groq_api_key:
        raise RuntimeError("GROQ_API_KEY is not set. Copy .env.example to .env and add your free key from https://console.groq.com/keys")
    from langchain_groq import ChatGroq

    return ChatGroq(model=settings.groq_model, temperature=0, api_key=settings.groq_api_key, timeout=30, max_retries=2)


def build_agent(settings: Settings | None = None, llm=None, guide=None) -> TripMateAgent:
    """Composition root: wires settings -> logging -> RAG index -> tools -> LLM -> agent."""

    from tripmate.logging_setup import setup_logging
    from tripmate.rag.ingest import load_or_build_index
    from tripmate.tools.destination_guide import DestinationGuide
    from tripmate.tools.registry import build_tools

    settings = settings or Settings.from_env()
    setup_logging(settings.log_level, settings.log_file)

    if guide is None:
        store = load_or_build_index(settings)

        print("\n===== TRIPMATE RAG RUNTIME =====")
        print("Backend:", settings.embedding_backend)
        print("Embedder:", store.embedder.name)
        print("Min score:", settings.rag_min_score)
        print("Relative margin:", settings.rag_rel_margin)
        print("Top K:", settings.rag_top_k)
        print("Indexed chunks:", len(store.chunks))
        print("Tokyo visa chunks:", [
            c.text for c in store.chunks
            if c.city == "Tokyo" and c.section == "Visa & Entry"
        ])
        print("================================\n")

        guide = DestinationGuide(
            store,
            settings.rag_top_k,
            settings.rag_min_score,
            settings.rag_rel_margin
        )

    tools = build_tools(settings, guide)

    return TripMateAgent(
        llm or create_llm(settings),
        tools,
        settings
    )