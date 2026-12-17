"""Flask app.   GET / (chat UI)   POST /chat {"query": "..."}   GET /health        Run: python app.py"""
from __future__ import annotations

from pathlib import Path

from flask import Flask, jsonify, request, send_from_directory

from tripmate.agent.graph import TripMateAgent, build_agent


def create_app(agent: TripMateAgent | None = None) -> Flask:
    static_dir = Path(__file__).parent / "static"
    app = Flask(__name__, static_folder=str(static_dir), static_url_path="/static")
    holder = {"agent": agent}

    def get_agent() -> TripMateAgent:
        if holder["agent"] is None:  # lazy: app starts (and /health works) even before the LLM is configured
            holder["agent"] = build_agent()

        print("AGENT TYPE:", type(holder["agent"]))
        return holder["agent"]

    @app.get("/")
    def index():
        return send_from_directory(static_dir, "index.html")

    @app.get("/health")
    def health():
        return jsonify(status="ok")

    @app.post("/chat")
    def chat():
        body = request.get_json(silent=True)
        if not isinstance(body, dict) or "query" not in body:
            return jsonify(error="Send JSON like {\"query\": \"...\"}"), 400
        try:
            ag = get_agent()
        except RuntimeError as exc:  # e.g. missing GROQ_API_KEY
            return jsonify(error=str(exc)), 503
        result = ag.run(body["query"], body.get("history"))
        if result.error == "invalid_input":
            return jsonify(error=result.answer), 400
        status = 503 if result.error in {"llm_unavailable"} else 200
        return jsonify(answer=result.answer, tools_used=result.tools_used, trace=result.trace, error=result.error), status

    return app

app = create_app()

if __name__ == "__main__":

    app.run(host="0.0.0.0", port=5000, debug=False, use_reloader=False)
