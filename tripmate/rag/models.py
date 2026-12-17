from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Chunk:
    id: str
    city_key: str
    city: str
    country: str
    section: str
    text: str  # "Tokyo (Japan) - Packing Tips: ..." — prefixed so the embedding knows the city
    source: str

    def to_dict(self) -> dict:
        return asdict(self)
