"""Runs the README example queries against the REAL agent and saves full traces to traces/*.json.

    python scripts/run_examples.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from tripmate.agent.graph import build_agent  # noqa: E402

EXAMPLES = {
    "01_single_tool_rag": "Do I need a visa to visit Tokyo? I'm a US citizen.",
    "02_single_tool_weather": "How warm and rainy is Bangkok in July?",
    "03_multi_tool_packing": "What should I pack for Reykjavik in December?",
    "04_out_of_scope": "Can you book my flight to Barcelona for next week?",
    "05_unsupported_city": "What's the best time to visit Berlin?",
    "06_ambiguous": "What should I pack?",
}

out_dir = Path(__file__).resolve().parent.parent / "traces"
out_dir.mkdir(exist_ok=True)
agent = build_agent()
for name, query in EXAMPLES.items():
    result = agent.run(query)
    (out_dir / f"{name}.json").write_text(
        json.dumps({"query": query, "tools_used": result.tools_used, "answer": result.answer, "trace": result.trace}, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print(f"\n=== {name}\nQ: {query}\nTools: {result.tools_used}\nA: {result.answer}")
