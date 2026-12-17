import pytest

from tripmate.rag.ingest import load_chunks, parse_destination_file
from tripmate.rag.embeddings import HashingEmbedder
from tripmate.rag.store import VectorStore


def test_ingestion_one_chunk_per_section(settings):
    chunks = load_chunks(settings.data_dir)
    assert len(chunks) == 20
    assert {c.city for c in chunks} == {"Tokyo", "Reykjavik", "Bangkok", "Barcelona"}
    assert {c.section for c in chunks} == {"Visa & Entry", "Best Time To Visit", "Local Customs", "Packing Tips", "Safety & Health"}
    assert all(c.text.startswith(f"{c.city} (") and "Note:" not in c.text for c in chunks)


def test_search_returns_relevant_chunk_for_named_city(guide):
    out = guide.search("what should I pack", city="Reykjavik")
    assert out and all(t.startswith("Reykjavik") for t in out)
    assert any("Packing Tips" in t for t in out)


def test_city_inferred_from_query_text(guide):
    out = guide.search("Is tap water safe to drink in Tokyo?")
    assert out and all(t.startswith("Tokyo") for t in out)


def test_country_name_maps_to_city(guide):
    assert all(t.startswith("Bangkok") for t in guide.search("customs in Thailand"))


def test_comparison_returns_each_city(guide):
    out = guide.search("compare visa rules for Tokyo and Barcelona")
    assert {t.split(" ")[0] for t in out} >= {"Tokyo", "Barcelona"}


def test_unsupported_city_returns_no_data_not_nearest_match(guide):
    out = guide.search("visa rules", city="Berlin")
    assert len(out) == 1 and out[0].startswith("NO_DATA") and "Berlin" in out[0]


def test_irrelevant_query_returns_no_data(guide):
    assert guide.search("quantum chromodynamics lagrangian")[0].startswith("NO_DATA")


@pytest.mark.parametrize("bad", ["", "   ", None, "x" * 501])
def test_invalid_queries_raise(guide, bad):
    with pytest.raises(ValueError):
        guide.search(bad)


def test_faiss_index_roundtrip(settings, tmp_path):
    emb = HashingEmbedder()
    store = VectorStore.build(load_chunks(settings.data_dir), emb)
    store.save(tmp_path, "fp1")
    assert VectorStore.load(tmp_path, emb, "fp1") is not None
    assert VectorStore.load(tmp_path, emb, "different") is None  # stale index is rejected
