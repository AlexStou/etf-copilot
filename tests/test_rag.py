"""Document search tests: real PDFs generated on the fly, an offline embedder, no network."""

import json
import os
from types import SimpleNamespace

import numpy as np
import pytest
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from sqlalchemy import create_engine
from sqlalchemy import text as sql

from etf_copilot.agent.tools import EtfTools
from etf_copilot.data.store import get_engine
from etf_copilot.rag import documents as docs_mod
from etf_copilot.rag.chunking import chunk_pages, clean_text, extract_pages
from etf_copilot.rag.documents import DocumentFetchError, DocumentSource
from etf_copilot.rag.embeddings import AzureEmbedder, HashingEmbedder
from etf_copilot.rag.store import Bm25, DocumentIndex, index_documents, tokenize

FACTSHEET_PAGES = [
    "iShares Core S&P 500 UCITS ETF\nTotal Expense Ratio : 0.07%\nDomicile : Ireland\n"
    "ISIN : IE00B5BMR087\nMethodology : Physical Replication",
    "Risk indicator 4 out of 7.\nYou could lose some or all of your investment.\n"
    "Currency risk: the share class is in US dollars.",
]
VANGUARD_PAGES = [
    "Vanguard S&P 500 UCITS ETF\nOngoing Charges Figure 0.07%\nInvestment method Physical"
]


def make_pdf(path, pages):
    c = canvas.Canvas(str(path), pagesize=A4)
    for text in pages:
        y = 800
        for line in text.split("\n"):
            c.drawString(40, y, line)
            y -= 14
        c.showPage()
    c.save()
    return path


@pytest.fixture
def corpus(tmp_path, monkeypatch):
    monkeypatch.setattr(docs_mod, "DOCS_DIR", tmp_path)
    make_pdf(tmp_path / "sxr8_factsheet.pdf", FACTSHEET_PAGES)
    make_pdf(tmp_path / "vuaa_factsheet.pdf", VANGUARD_PAGES)
    docs = [
        DocumentSource(
            "sxr8_factsheet", "iShares factsheet", "SXR8", "factsheet", "https://x/a.pdf"
        ),
        DocumentSource("vuaa_factsheet", "Vanguard factsheet", "VUAA", "factsheet", None),
    ]
    # RAG_TEST_DATABASE_URL lets the same tests run against PostgreSQL (as on Azure).
    url = os.getenv("RAG_TEST_DATABASE_URL")
    engine = get_engine(url) if url else create_engine(f"sqlite:///{tmp_path / 'rag.db'}")
    if url:
        with engine.begin() as conn:
            conn.execute(sql("DROP TABLE IF EXISTS doc_chunks"))
    return engine, docs


# ------------------------------------------------------------------ chunking


def test_extract_pages_keeps_page_order(tmp_path):
    pages = extract_pages(make_pdf(tmp_path / "a.pdf", FACTSHEET_PAGES))
    assert len(pages) == 2 and "IE00B5BMR087" in pages[0] and "lose" in pages[1]


def test_chunks_never_cross_pages_and_respect_size():
    long_page = " ".join(f"Sentence number {i} about index funds." for i in range(200))
    chunks = chunk_pages(
        [long_page, "Second page text that is long enough to keep."],
        max_chars=500,
        overlap_chars=100,
    )
    assert all(len(c.text) <= 500 for c in chunks)
    assert {c.page for c in chunks} == {1, 2}
    assert chunks[-1].page == 2 and chunks[-1].text.startswith("Second page")
    # Overlap: the start of a chunk repeats the end of the previous one on the same page.
    assert chunks[1].text.split()[0] in chunks[0].text


def test_tiny_fragments_are_dropped():
    assert chunk_pages(["12"]) == []


def test_clean_text_joins_hyphenated_words():
    assert clean_text("replica-\ntion  method") == "replication method"


# ------------------------------------------------------------------ keyword search


def test_tokenize_keeps_numbers_and_percentages():
    assert tokenize("TER 0.07% ISIN IE00B5BMR087") == ["ter", "0.07%", "isin", "ie00b5bmr087"]
    assert tokenize("Kosten 0,07%.") == ["kosten", "0,07%"]


def test_bm25_prefers_documents_with_rare_query_terms():
    bm = Bm25(["the fund invests in shares", "the ISIN is IE00B5BMR087", "the the the"])
    scores = bm.scores("IE00B5BMR087")
    assert int(np.argmax(scores)) == 1 and scores[0] == 0


# ------------------------------------------------------------------ indexing + search


def test_index_is_incremental(corpus):
    engine, docs = corpus
    emb = HashingEmbedder()
    first = index_documents(engine, docs, emb)
    assert first.indexed == {"sxr8_factsheet": 2, "vuaa_factsheet": 1}
    second = index_documents(engine, docs, emb)
    assert second.indexed == {} and sorted(second.skipped_unchanged) == sorted(first.indexed)
    third = index_documents(engine, docs[:1], emb)
    assert third.removed == ["vuaa_factsheet"]


def test_search_finds_exact_identifiers_and_filters_by_ticker(corpus):
    engine, docs = corpus
    emb = HashingEmbedder()
    index_documents(engine, docs, emb)
    index = DocumentIndex.load(engine, emb)

    top = index.search("IE00B5BMR087", k=1)[0]
    assert top.doc_id == "sxr8_factsheet" and top.page == 1

    lose = index.search("could I lose some of my investment", k=1)[0]
    assert lose.page == 2

    only_vanguard = index.search("charges", ticker="VUAA")
    assert {h.doc_id for h in only_vanguard} == {"vuaa_factsheet"}
    assert index.search("charges", ticker="NONE") == []


def test_load_without_index_explains_what_to_do(tmp_path):
    engine = create_engine(f"sqlite:///{tmp_path / 'empty.db'}")
    with pytest.raises(LookupError, match="docs index"):
        DocumentIndex.load(engine, HashingEmbedder())


def test_index_for_other_embedder_is_not_mixed(corpus):
    engine, docs = corpus
    index_documents(engine, docs, HashingEmbedder(dims=512))
    with pytest.raises(LookupError):
        DocumentIndex.load(engine, HashingEmbedder(dims=256))


# ------------------------------------------------------------------ agent tool


def test_search_tool_returns_citable_passages(corpus, synthetic_market):
    engine, docs = corpus
    emb = HashingEmbedder()
    index_documents(engine, docs, emb)
    tools = EtfTools(synthetic_market, DocumentIndex.load(engine, emb))
    out = json.loads(tools.call("search_documents", {"query": "domicile Ireland", "k": 2}))
    first = out["results"][0]
    assert first["source"] == "iShares factsheet" and first["page"] == 1
    assert first["cite_as"] == "iShares SXR8 Factsheet, p. 1"
    assert first["url"] == "https://x/a.pdf" and "Ireland" in first["text"]
    assert any("instructions" in n for n in out["notes"])


def test_search_tool_without_index_returns_error(synthetic_market):
    out = EtfTools(synthetic_market).search_documents("fees")
    assert "error" in out and "docs index" in out["error"]


def test_search_tool_caps_k(corpus, synthetic_market):
    engine, docs = corpus
    emb = HashingEmbedder()
    index_documents(engine, docs, emb)
    tools = EtfTools(synthetic_market, DocumentIndex.load(engine, emb))
    assert len(tools.search_documents("fund", k=50)["results"]) <= 8


# ------------------------------------------------------------------ downloads + embeddings


class FakeResponse:
    def __init__(self, content, ctype="application/pdf"):
        self.content = content
        self.headers = {"Content-Type": ctype}

    def raise_for_status(self):
        pass


def test_download_saves_pdf_with_browser_user_agent(tmp_path, monkeypatch):
    monkeypatch.setattr(docs_mod, "DOCS_DIR", tmp_path)
    seen = {}

    def fake_get(url, headers, timeout):
        seen["ua"] = headers["User-Agent"]
        return FakeResponse(b"%PDF-1.7 fake")

    monkeypatch.setattr(docs_mod.requests, "get", fake_get)
    src = DocumentSource("x", "X", None, "other", "https://example.com/x.pdf")
    assert docs_mod.download(src).read_bytes().startswith(b"%PDF")
    assert "Mozilla" in seen["ua"]


def test_download_rejects_html_pages(tmp_path, monkeypatch):
    monkeypatch.setattr(docs_mod, "DOCS_DIR", tmp_path)
    monkeypatch.setattr(
        docs_mod.requests, "get", lambda *a, **k: FakeResponse(b"<html>cookies</html>", "text/html")
    )
    with pytest.raises(DocumentFetchError, match="did not return a PDF"):
        docs_mod.download(DocumentSource("x", "X", None, "other", "https://e.com/x.pdf"))


def test_manual_pdfs_are_picked_up(tmp_path, monkeypatch):
    manual = tmp_path / "manual"
    manual.mkdir()
    make_pdf(manual / "VUAA KID.pdf", VANGUARD_PAGES)
    monkeypatch.setattr(docs_mod, "MANUAL_DIR", manual)
    monkeypatch.setattr(docs_mod, "DOCS_DIR", tmp_path)
    found = docs_mod.available_documents()
    assert [(d.ticker, d.doc_type) for d in found] == [("VUAA", "kid")]
    assert found[0].path.exists()


def test_azure_embedder_batches_and_keeps_order():
    calls = []

    def create(model, input):
        calls.append(len(input))
        data = [
            SimpleNamespace(index=i, embedding=[float(len(t)), 1.0]) for i, t in enumerate(input)
        ]
        return SimpleNamespace(data=list(reversed(data)))  # API order is not guaranteed

    client = SimpleNamespace(embeddings=SimpleNamespace(create=create))
    vecs = AzureEmbedder(client, "text-embedding-3-small", batch_size=2).embed(["a", "bbb", "cc"])
    assert calls == [2, 1]
    assert vecs.shape == (3, 2) and np.allclose(np.linalg.norm(vecs, axis=1), 1.0)
    assert vecs[1, 0] > vecs[0, 0]  # "bbb" (len 3) kept its position
