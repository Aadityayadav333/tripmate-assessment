"""CLI:  python cli.py "What should I pack for Reykjavik in December?"   |   python cli.py  (interactive)"""
import argparse
import json

from tripmate.agent.graph import build_agent


def show(result, verbose: bool) -> None:
    if verbose:
        print("\n--- TRACE ---")
        for e in result.trace:
            if e["type"] == "llm_decision":
                for c in e["tool_calls"]:
                    print(f"[step {e['step']}] LLM chose tool {c['name']} args={json.dumps(c['args'])}\n          why: {c['reason'] or '(none given)'}")
                if not e["tool_calls"]:
                    print(f"[step {e['step']}] LLM answered directly (no tool call)")
            elif e["type"] == "tool_result":
                print(f"          -> {e['name']} ok={e['ok']} ({e['duration_ms']} ms): {json.dumps(e['result'], ensure_ascii=False)[:300]}")
            elif e["type"] == "error":
                print(f"[error] {e['message']}")
        print("--------------")
    print(f"\nTripMate: {result.answer}\n")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("query", nargs="?")
    p.add_argument("-v", "--verbose", action="store_true", help="print the reasoning/tool trace")
    args = p.parse_args()
    agent = build_agent()
    if args.query is not None:
        show(agent.run(args.query), args.verbose)
        return
    print("TripMate (type 'quit' to exit)")
    while True:
        try:
            q = input("You: ")
        except (EOFError, KeyboardInterrupt):
            break
        if q.strip().lower() in {"quit", "exit"}:
            break
        show(agent.run(q), args.verbose)


if __name__ == "__main__":
    main()
