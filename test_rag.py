"""In-domain RAG edge-case tests for root ingest.py and query.py."""

from __future__ import annotations

import shutil
from pathlib import Path
import chromadb
import pytest

from ingest import chunk_text, ingest_directory
from query import retrieve_context, synthesize_answer


def test_chunk_text_preserves_word_boundaries():
    text = "IRF540N Rds(on) = 0.044 ohm at 25 C; R_theta_JA = 62.0 C/W without heatsink."
    chunks = chunk_text(text, chunk_size=35, overlap=10)
    assert len(chunks) >= 2
    for c in chunks:
        assert not c.startswith("_JA")
        assert not c.startswith("044")


def test_ingest_idempotent_stale_cleanup_and_isolated_collection(tmp_path: Path):
    kb = tmp_path / "kb"
    db = tmp_path / "db"
    kb.mkdir()

    # Unrelated collection must remain untouched
    client = chromadb.PersistentClient(path=str(db))
    other = client.get_or_create_collection("unrelated_collection")
    other.upsert(documents=["Keep me"], ids=["keep-1"])

    (kb / "doc1.md").write_text("IRF540N max Vds is 100 V.", encoding="utf-8")
    (kb / "old_5g.md").write_text("5G NR RSRP < -112 dBm handover failure.", encoding="utf-8")
    c1 = ingest_directory(kb_dir=kb, db_dir=db)
    c2 = ingest_directory(kb_dir=kb, db_dir=db)
    assert c1 == c2 == 2

    # Remove old_5g.md and re-ingest -> stale chunk must be deleted
    (kb / "old_5g.md").unlink()
    c3 = ingest_directory(kb_dir=kb, db_dir=db)
    assert c3 == 1
    assert other.count() == 1


@pytest.mark.parametrize(
    ("question", "expected_tokens"),
    [
        ("What is the maximum Vds of IRF540N?", ["100 V"]),
        ("What is Rds(on) at 25 C?", ["0.044", "Rds(on)"]),
        ("What is RθJA without a heatsink?", ["62.0"]),
        ("What is the thermal resistance with an extruded heatsink?", ["12.5"]),
        ("How do you calculate ohmic conduction power loss P_loss?", ["P_loss", "I_d^2"]),
        ("What is the maximum junction temperature Tj?", ["175"]),
        ("What happens when enclosure temperature exceeds 85 C?", ["85 C"]),
        ("What is the 24 V supply bus brownout threshold?", ["18.0 V"]),
        ("How do you prevent inductive ringing spikes above 100 V?", ["TVS", "snubber"]),
        ("What triggers gate-drive undervoltage lockout UVLO?", ["18.0 V", "UVLO"]),
    ],
)
def test_in_domain_rag_retrieval_relevance(tmp_path: Path, question: str, expected_tokens: list[str]):
    kb = tmp_path / "kb"
    db = tmp_path / "db"
    kb.mkdir()
    shutil.copy(Path("knowledge_base/irf540n_mosfet_guide.md"), kb / "irf540n_mosfet_guide.md")
    # Include an unrelated 5G doc to ensure IoT doc outranks it
    (kb / "5g_nr_notes.md").write_text("5G NR BLER > 10% and RSRP < -112 dBm indicates cell edge.", encoding="utf-8")

    ingest_directory(kb_dir=kb, db_dir=db)
    hits = retrieve_context(question, db_dir=db)
    assert len(hits) >= 1
    assert hits[0]["source"] == "irf540n_mosfet_guide.md"
    combined = " ".join(h["text"] for h in hits)
    assert any(tok.lower() in combined.lower() for tok in expected_tokens)
    ans = synthesize_answer(question, hits, mock_llm=True)
    assert "irf540n_mosfet_guide.md" in ans


def test_query_handles_empty_and_uninitialized_db(tmp_path: Path):
    assert retrieve_context("", db_dir=tmp_path / "missing_db") == []
    assert retrieve_context("What is Vds?", db_dir=tmp_path / "missing_db") == []
