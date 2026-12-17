"""Input validation applied before anything reaches the LLM."""
from __future__ import annotations

import re

MAX_QUERY_CHARS = 1000
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class InvalidInput(ValueError):
    """Raised for empty / malformed user input."""


def validate_query(query: object) -> str:
    if not isinstance(query, str):
        raise InvalidInput("Your question must be text.")
    cleaned = _CONTROL.sub("", query).strip()
    if not cleaned:
        raise InvalidInput("Your question is empty. Ask me about visas, weather, packing, customs or safety for a destination.")
    if len(cleaned) > MAX_QUERY_CHARS:
        raise InvalidInput(f"Your question is too long ({len(cleaned)} characters). Please keep it under {MAX_QUERY_CHARS}.")
    return cleaned



MAX_HISTORY_MESSAGES = 12
MAX_HISTORY_CHARS = 2000


def validate_history(history: object) -> list[dict]:
    """Prior turns as [{"role": "user"|"assistant", "content": str}, ...]; keeps the most recent ones."""
    if history is None:
        return []
    if not isinstance(history, list):
        raise InvalidInput("history must be a list of {role, content} messages.")
    cleaned = []
    for item in history:
        if not isinstance(item, dict) or item.get("role") not in {"user", "assistant"} or not isinstance(item.get("content"), str):
            raise InvalidInput("Each history item must look like {'role': 'user' or 'assistant', 'content': '...'}.")
        text = _CONTROL.sub("", item["content"]).strip()
        if text:
            cleaned.append({"role": item["role"], "content": text[:MAX_HISTORY_CHARS]})
    return cleaned[-MAX_HISTORY_MESSAGES:]