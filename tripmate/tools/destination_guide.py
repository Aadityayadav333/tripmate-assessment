"""RAG tool core: search_destination_guide(query) -> List[str]."""
from __future__ import annotations

import logging

from tripmate.destinations import find_destinations_in_text, resolve_destination, supported_cities
from tripmate.logging_setup import log_event
from tripmate.rag.store import VectorStore

logger = logging.getLogger("tripmate.tools.destination_guide")
MAX_QUERY_CHARS = 500

TOPIC_TO_SECTION = {
    "visa": "Visa & Entry",
    "best_time": "Best Time To Visit",
    "customs": "Local Customs",
    "packing": "Packing Tips",
    "safety": "Safety & Health",
}


def _normalise_topic(topic: str | None) -> str | None:
    if topic is None:
        return None
    t = str(topic).strip().lower()
    if t in {"", "null", "none"}:
        return None
    if t not in TOPIC_TO_SECTION:
        raise ValueError(f"unknown topic '{topic}'. Use one of: {', '.join(TOPIC_TO_SECTION)}")
    return t


class DestinationGuide:
    def __init__(self, store: VectorStore, top_k: int = 3, min_score: float = 0.30, rel_margin: float = 0.12):
        self.store = store
        self.top_k = top_k
        self.min_score = min_score
        self.rel_margin = rel_margin

    def search_detailed(self, query: str, city: str | None = None, topic: str | None = None) -> list[dict]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string")
        if len(query) > MAX_QUERY_CHARS:
            raise ValueError(f"query too long (max {MAX_QUERY_CHARS} characters)")
        topic = _normalise_topic(topic)

        # 1. Which destination(s) is this about?
        if city:
            dest = resolve_destination(city)
            if dest is None:
                return []  # explicit city we do not cover -> no data (never the "nearest" city)
            wanted = [dest]
        else:
            wanted = find_destinations_in_text(query)
        if not wanted:
            return []  # no destination identified -> never mix chunks from unrelated cities

        # 2. Vector search over every chunk (only 20), then apply the filters.
        raw_hits = self.store.search(query)
        log_event(
            logger,
            "rag_raw_scores",
            level=logging.DEBUG,  # set LOG_LEVEL=DEBUG to see it
            query=query,
            top=[{"city": c.city, "section": c.section, "score": round(s, 4)} for c, s in raw_hits[:5]],
        )

        hits = [(c, s) for c, s in raw_hits if s >= self.min_score]
        if topic:
            hits = [(c, s) for c, s in hits if c.section == TOPIC_TO_SECTION[topic]]

        keys = {d.key for d in wanted}
        groups: dict[str, list] = {}
        for c, s in hits:  # hits are sorted best-first
            if c.city_key in keys:
                groups.setdefault(c.city_key, []).append((c, s))

        # 3. Per city (so a comparison keeps every city): keep only chunks close to that city's best score,
        #    so a visa question does not drag in loosely-related customs/packing chunks.
        selected: list[tuple] = []
        for group in groups.values():
            best = group[0][1]
            selected.extend([h for h in group if h[1] >= best - self.rel_margin][: self.top_k])
        hits = sorted(selected, key=lambda h: -h[1])

        return [
            {"city": c.city, "section": c.section, "score": round(s, 4), "text": c.text, "source": c.source}
            for c, s in hits
        ]

    def search(self, query: str, city: str | None = None, topic: str | None = None) -> list[str]:
        """Public tool contract: returns a list of text chunks (or a single explanatory string)."""
        results = self.search_detailed(query, city, topic)
        log_event(
            logger,
            "rag_search",
            query=query,
            city=city,
            topic=topic,
            hits=[{"city": r["city"], "section": r["section"], "score": r["score"]} for r in results],
        )
        if results:
            return [r["text"] for r in results]

        supported = ", ".join(supported_cities())
        if city and resolve_destination(city) is None:
            return [f"NO_DATA: '{city}' is not in the TripMate destination guide. Supported destinations: {supported}."]
        if not city and not find_destinations_in_text(query):
            return [f"NO_DATA: no supported destination was named. Supported destinations: {supported}."]
        return [f"NO_DATA: nothing relevant found in the destination guide for this question. Supported destinations: {supported}."]