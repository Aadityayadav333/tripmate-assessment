"""Single source of truth for the destinations TripMate supports."""
from __future__ import annotations

import re
from dataclasses import dataclass
import difflib


@dataclass(frozen=True)
class Destination:
    key: str
    city: str
    country: str
    lat: float
    lon: float
    aliases: tuple[str, ...]


DESTINATIONS: dict[str, Destination] = {
    d.key: d
    for d in (
        Destination("tokyo", "Tokyo", "Japan", 35.6762, 139.6503, ("tokyo", "japan")),
        Destination("reykjavik", "Reykjavik", "Iceland", 64.1466, -21.9426, ("reykjavik", "reykjavík", "iceland")),
        Destination("bangkok", "Bangkok", "Thailand", 13.7563, 100.5018, ("bangkok", "thailand")),
        Destination("barcelona", "Barcelona", "Spain", 41.3874, 2.1686, ("barcelona", "spain")),
    )
}


def supported_cities() -> list[str]:
    return [d.city for d in DESTINATIONS.values()]


FUZZY_CUTOFF = 0.8  # catches typos ("Reykjavil") but not other real cities (Kyoto, Osaka, Berlin, Bangalore)


def resolve_destination(name: str | None, fuzzy: bool = True) -> Destination | None:
    """Match a city/country name: exact (case-insensitive) first, then a close spelling (typo tolerance)."""
    if not name:
        return None
    needle = name.strip().lower()
    for d in DESTINATIONS.values():
        if needle in d.aliases:
            return d
    if fuzzy and len(needle) >= 5:
        by_alias = {a: d for d in DESTINATIONS.values() for a in d.aliases}
        match = difflib.get_close_matches(needle, list(by_alias), n=1, cutoff=FUZZY_CUTOFF)
        if match:
            return by_alias[match[0]]
    return None


def find_destinations_in_text(text: str) -> list[Destination]:
    found = []
    for d in DESTINATIONS.values():
        if any(re.search(rf"\b{re.escape(a)}\b", text, re.IGNORECASE) for a in d.aliases):
            found.append(d)
    return found
