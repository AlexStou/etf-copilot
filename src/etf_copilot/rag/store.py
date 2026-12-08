"""Store document chunks with their embeddings, and search them.

Storage: one table in the same database as the market data (SQLite locally, PostgreSQL in
Azure). Vectors are stored as float32 bytes. For a few hundred chunks, loading them into
numpy and computing cosine similarity is instant; a larger corpus would move to a vector
index such as Azure AI Search or pgvector behind the same ``search`` interface.

Ranking is hybrid: semantic similarity (embeddings) catches paraphrases ("annual fee" vs
"ongoing charges"), while BM25 keyword scoring catches exact terms embeddings can miss
(ISINs, "TER", tickers). The two scores are normalised and blended.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from sqlalchemy import Column, Float, Integer, LargeBinary, MetaData, String, Table, Text, select
from sqlalchemy.engine import Engine

from etf_copilot.rag.chunking import chunk_pages, extract_pages
from etf_copilot.rag.documents import DocumentSource, file_hash
from etf_copilot.rag.embeddings import Embedder

_metadata = MetaData()
chunks_table = Table(
    "doc_chunks",
    _metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("doc_id", String(120), index=True, nullable=False),
    Column("title", String(300), nullable=False),
    Column("ticker", String(16)),
    Column("doc_type", String(32)),
    Column("url", Text),
    Column("file_hash", String(64), nullable=False),
    Column("embedder", String(120), nullable=False),
    Column("page", Integer, nullable=False),
    Column("chunk_index", Integer, nullable=False),
    Column("text", Text, nullable=False),
    Column("embedding", LargeBinary, nullable=False),
    Column("dims", Integer, nullable=False),
    Column("char_count", Float),
)


# --------------------------------------------------------------------------- indexing


@dataclass
class IndexReport:
    indexed: dict[str, int] = field(default_factory=dict)  # doc_id -> chunks
    skipped_unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def index_documents(
    engine: Engine,
    documents: list[DocumentSource],
    embedder: Embedder,
    rebuild: bool = False,
    prune: bool = True,
) -> IndexReport:
    """(Re)index PDFs. Unchanged files are skipped, so re-running only costs new embeddings.

    ``prune`` removes documents that are no longer on disk. The scheduled cloud refresh
    turns it off, so one failed download doesn't delete a document from the index.
    """
    _metadata.create_all(engine)
    report = IndexReport()

    with engine.begin() as conn:
        existing = {
            (r.doc_id, r.file_hash, r.embedder)
            for r in conn.execute(
                select(
                    chunks_table.c.doc_id, chunks_table.c.file_hash, chunks_table.c.embedder
                ).distinct()
            )
        }
        if rebuild:
            conn.execute(chunks_table.delete())
            existing = set()
        wanted = {d.doc_id for d in documents}
        for doc_id in ({e[0] for e in existing} - wanted) if prune else ():
            conn.execute(chunks_table.delete().where(chunks_table.c.doc_id == doc_id))
            report.removed.append(doc_id)

    for doc in documents:
        digest = file_hash(doc.path)
        if (doc.doc_id, digest, embedder.name) in existing:
            report.skipped_unchanged.append(doc.doc_id)
            continue
        pages = extract_pages(doc.path)
        chunks = chunk_pages(pages)
        if not chunks:
            report.warnings.append(f"{doc.doc_id}: no text found (scanned image PDF?)")
            continue
        vectors = embedder.embed([f"{doc.title}\n{c.text}" for c in chunks])
        rows = [
            {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "ticker": doc.ticker,
                "doc_type": doc.doc_type,
                "url": doc.url,
                "file_hash": digest,
                "embedder": embedder.name,
                "page": c.page,
                "chunk_index": c.index,
                "text": c.text,
                "embedding": vec.astype(np.float32).tobytes(),
                "dims": int(vec.shape[0]),
                "char_count": float(len(c.text)),
            }
            for c, vec in zip(chunks, vectors, strict=True)
        ]
        with engine.begin() as conn:
            conn.execute(chunks_table.delete().where(chunks_table.c.doc_id == doc.doc_id))
            conn.execute(chunks_table.insert(), rows)
        report.indexed[doc.doc_id] = len(rows)
    return report


# --------------------------------------------------------------------------- search


# Words, numbers with decimal point or comma, and a trailing % ("0.07%", "0,07%").
_TOKEN = re.compile(r"[a-z0-9]+(?:[.,][0-9]+)*%?")


def tokenize(text: str) -> list[str]:
    return _TOKEN.findall(text.lower())


class Bm25:
    """Classic BM25 keyword ranking over the chunk texts."""

    def __init__(self, docs: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.tokens = [tokenize(d) for d in docs]
        self.tf = [Counter(t) for t in self.tokens]
        self.lengths = np.array([len(t) for t in self.tokens], dtype=float)
        self.avg_len = float(self.lengths.mean()) if len(docs) else 0.0
        df = Counter(term for toks in self.tokens for term in set(toks))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def scores(self, query: str) -> np.ndarray:
        out = np.zeros(len(self.tokens))
        for term in set(tokenize(query)):
            idf = self.idf.get(term)
            if idf is None:
                continue
            for i, tf in enumerate(self.tf):
                f = tf.get(term, 0)
                if f:
                    denom = f + self.k1 * (1 - self.b + self.b * self.lengths[i] / self.avg_len)
                    out[i] += idf * f * (self.k1 + 1) / denom
        return out


def _minmax(x: np.ndarray) -> np.ndarray:
    lo, hi = float(x.min()), float(x.max())
    return np.zeros_like(x) if hi - lo < 1e-12 else (x - lo) / (hi - lo)


@dataclass
class SearchHit:
    doc_id: str
    title: str
    ticker: str | None
    doc_type: str | None
    url: str | None
    page: int
    text: str
    score: float
    semantic: float
    keyword: float


class DocumentIndex:
    """Loaded chunks plus their vectors; answers search queries."""

    def __init__(self, chunks: pd.DataFrame, vectors: np.ndarray, embedder: Embedder):
        self.chunks = chunks.reset_index(drop=True)
        self.vectors = vectors
        self.embedder = embedder
        self.bm25 = Bm25(self.chunks["text"].tolist())

    @classmethod
    def load(cls, engine: Engine, embedder: Embedder) -> DocumentIndex:
        _metadata.create_all(engine)
        with engine.connect() as conn:
            rows = (
                conn.execute(select(chunks_table).where(chunks_table.c.embedder == embedder.name))
                .mappings()
                .all()
            )
        if not rows:
            raise LookupError(
                "No indexed documents. Run `etf-copilot docs fetch` and "
                "`etf-copilot docs index` first."
            )
        df = pd.DataFrame(rows)
        vectors = np.vstack([np.frombuffer(b, dtype=np.float32) for b in df["embedding"]])
        return cls(df.drop(columns=["embedding"]), vectors, embedder)

    @property
    def documents(self) -> list[dict]:
        g = self.chunks.groupby(["doc_id", "title", "ticker", "doc_type"], dropna=False)
        return [
            {
                "doc_id": k[0],
                "title": k[1],
                "ticker": k[2],
                "doc_type": k[3],
                "chunks": len(v),
                "pages": int(v["page"].max()),
            }
            for k, v in g
        ]

    def search(
        self,
        query: str,
        k: int = 4,
        ticker: str | None = None,
        doc_type: str | None = None,
        semantic_weight: float = 0.7,
    ) -> list[SearchHit]:
        mask = np.ones(len(self.chunks), dtype=bool)
        if ticker:
            mask &= (self.chunks["ticker"].fillna("").str.upper() == ticker.upper()).to_numpy()
        if doc_type:
            mask &= (self.chunks["doc_type"] == doc_type).to_numpy()
        if not mask.any():
            return []

        qvec = self.embedder.embed([query])[0]
        semantic = self.vectors @ qvec
        keyword = self.bm25.scores(query)
        idx = np.flatnonzero(mask)
        sem, kw = _minmax(semantic[idx]), _minmax(keyword[idx])
        blended = semantic_weight * sem + (1 - semantic_weight) * kw
        order = idx[np.argsort(-blended)][:k]
        pos = {int(i): j for j, i in enumerate(idx)}

        hits = []
        for i in order:
            row = self.chunks.iloc[int(i)]
            j = pos[int(i)]
            hits.append(
                SearchHit(
                    doc_id=row["doc_id"],
                    title=row["title"],
                    ticker=row["ticker"] if isinstance(row["ticker"], str) else None,
                    doc_type=row["doc_type"],
                    url=row["url"] if isinstance(row["url"], str) else None,
                    page=int(row["page"]),
                    text=row["text"],
                    score=float(blended[j]),
                    semantic=float(semantic[i]),
                    keyword=float(keyword[i]),
                )
            )
        return hits
