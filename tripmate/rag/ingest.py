"""Ingestion: destination .txt files -> section chunks -> embeddings -> FAISS index on disk.

Run:  python -m tripmate.rag.ingest
"""
from __future__ import annotations

import hashlib
import re
from pathlib import Path

from tripmate.config import Settings
from tripmate.destinations import resolve_destination
from tripmate.logging_setup import log_event, setup_logging
from tripmate.rag.embeddings import Embedder, get_embedder
from tripmate.rag.models import Chunk
from tripmate.rag.store import VectorStore

import logging

logger = logging.getLogger("tripmate.rag.ingest")

SECTION_HEADERS = {"VISA & ENTRY", "BEST TIME TO VISIT", "LOCAL CUSTOMS", "PACKING TIPS", "SAFETY & HEALTH"}
_TITLE = re.compile(r"^DESTINATION GUIDE:\s*(?P<city>[^,]+),\s*(?P<country>.+)$", re.IGNORECASE)


def parse_destination_file(path: Path) -> list[Chunk]:
    """One chunk per section. The title and the disclaimer 'Note:' line are dropped from chunk bodies."""
    lines = path.read_text(encoding="utf-8").splitlines()
    city = country = None
    sections: dict[str, list[str]] = {}
    current: str | None = None

    for raw in lines:
        line = raw.strip()
        if not line:
            continue
        m = _TITLE.match(line)
        if m:
            city, country = m.group("city").strip().title(), m.group("country").strip().title()
            continue
        if line.startswith("Note:"):
            continue
        if line in SECTION_HEADERS:
            current = line.title().replace("&", "&")
            sections[current] = []
            continue
        if current is not None:
            sections[current].append(line)

    if not city or not country:
        raise ValueError(f"{path.name}: missing 'DESTINATION GUIDE: <City>, <Country>' title line")
    dest = resolve_destination(city)
    key = dest.key if dest else city.lower()

    chunks = []
    for section, body_lines in sections.items():
        body = " ".join(body_lines)
        chunks.append(
            Chunk(
                id=f"{key}:{section.lower().replace(' & ', '-').replace(' ', '-')}",
                city_key=key,
                city=city,
                country=country,
                section=section,
                text=f"{city} ({country}) - {section}: {body}",
                source=path.name,
            )
        )
    return chunks


def load_chunks(data_dir: Path) -> list[Chunk]:
    files = sorted(p for p in data_dir.glob("*.txt") if p.stem.lower() != "readme")
    if not files:
        raise FileNotFoundError(f"No destination .txt files found in {data_dir}")
    chunks: list[Chunk] = []
    for f in files:
        chunks.extend(parse_destination_file(f))
    return chunks


def data_fingerprint(data_dir: Path) -> str:
    h = hashlib.sha256()
    for p in sorted(data_dir.glob("*.txt")):
        h.update(p.name.encode())
        h.update(p.read_bytes())
    return h.hexdigest()[:16]


def build_index(settings: Settings, embedder: Embedder | None = None) -> VectorStore:
    embedder = embedder or get_embedder(settings.embedding_backend, settings.embedding_model)
    chunks = load_chunks(settings.data_dir)
    store = VectorStore.build(chunks, embedder)
    store.save(settings.index_dir, data_fingerprint(settings.data_dir))
    log_event(logger, "index_built", chunks=len(chunks), embedder=embedder.name, index_dir=str(settings.index_dir))
    return store


def load_or_build_index(settings: Settings, embedder: Embedder | None = None) -> VectorStore:
    """Load the cached FAISS index if it matches the data + embedder, otherwise rebuild it."""
    embedder = embedder or get_embedder(settings.embedding_backend, settings.embedding_model)
    store = VectorStore.load(settings.index_dir, embedder, data_fingerprint(settings.data_dir))
    if store is not None:
        log_event(logger, "index_loaded_from_cache", chunks=len(store.chunks), embedder=embedder.name)
        return store
    return build_index(settings, embedder)


if __name__ == "__main__":
    s = Settings.from_env()
    setup_logging(s.log_level, s.log_file)
    st = build_index(s)
    print(f"Indexed {len(st.chunks)} chunks from {s.data_dir} -> {s.index_dir}")
