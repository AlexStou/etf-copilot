"""Which documents the assistant can search, and downloading them.

Official issuer PDFs are listed in ``DOCUMENTS``. Any other PDF dropped into
``data/docs/manual/`` is indexed too (e.g. a KID you downloaded from the issuer's website).
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

import requests

from etf_copilot.config import PROJECT_ROOT, get_settings

DOCS_DIR = PROJECT_ROOT / "data" / "docs"
MANUAL_DIR = DOCS_DIR / "manual"

# Some issuer sites reject requests without a normal browser User-Agent.
_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/126.0 Safari/537.36"
    ),
    "Accept": "application/pdf,*/*",
}


@dataclass(frozen=True)
class DocumentSource:
    doc_id: str  # also the file name: data/docs/<doc_id>.pdf
    title: str
    ticker: str | None
    doc_type: str  # factsheet | kid | other
    url: str | None  # None for manually added files

    @property
    def path(self) -> Path:
        return DOCS_DIR / f"{self.doc_id}.pdf"


DOCUMENTS: list[DocumentSource] = [
    DocumentSource(
        doc_id="sxr8_factsheet",
        title="iShares Core S&P 500 UCITS ETF (Acc) - Factsheet",
        ticker="SXR8",
        doc_type="factsheet",
        url="https://www.ishares.com/gls-download/literature/fact-sheet/"
        "cspx-ishares-core-s-p-500-ucits-etf-fund-fact-sheet-en-de.pdf",
    ),
    DocumentSource(
        doc_id="sxr8_kid",
        title="iShares Core S&P 500 UCITS ETF (Acc) - Key Information Document",
        ticker="SXR8",
        doc_type="kid",
        url="https://www.blackrock.com/it/investitori-privati/literature/kiid/"
        "eu-priips-ishares-core-sp-500-ucits-etf-usd-acc-ie00b5bmr087-en.pdf",
    ),
    DocumentSource(
        doc_id="vuaa_factsheet",
        title="Vanguard S&P 500 UCITS ETF (USD) Accumulating - Factsheet",
        ticker="VUAA",
        doc_type="factsheet",
        url="https://fund-docs.vanguard.com/SandP_500_UCITS_ETF_USD_Accumulating_9694_NETH_INT_EN.pdf",
    ),
]


class DocumentFetchError(RuntimeError):
    pass


def download(source: DocumentSource, timeout: int | None = None) -> Path:
    """Download one PDF. Refuses anything that isn't a PDF (e.g. a cookie or error page)."""
    if not source.url:
        raise DocumentFetchError(f"{source.doc_id} has no URL")
    try:
        resp = requests.get(
            source.url, headers=_HEADERS, timeout=timeout or get_settings().http_timeout
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        raise DocumentFetchError(f"{source.doc_id}: download failed ({exc})") from exc
    if not resp.content.startswith(b"%PDF"):
        raise DocumentFetchError(
            f"{source.doc_id}: the server did not return a PDF (got "
            f"{resp.headers.get('Content-Type', 'unknown type')}). Download it in your browser "
            f"and save it as {source.path}"
        )
    source.path.parent.mkdir(parents=True, exist_ok=True)
    source.path.write_bytes(resp.content)
    return source.path


def manual_documents() -> list[DocumentSource]:
    """PDFs the user placed in data/docs/manual/ (title taken from the file name)."""
    if not MANUAL_DIR.exists():
        return []
    out = []
    for pdf in sorted(MANUAL_DIR.glob("*.pdf")):
        name = pdf.stem
        ticker = next((t for t in ("SXR8", "VUAA") if t.lower() in name.lower()), None)
        doc_type = "kid" if "kid" in name.lower() else "other"
        out.append(
            ManualDocument(
                doc_id=f"manual_{name.lower().replace(' ', '_')}",
                title=name.replace("_", " "),
                ticker=ticker,
                doc_type=doc_type,
                url=None,
                file=pdf,
            )
        )
    return out


@dataclass(frozen=True)
class ManualDocument(DocumentSource):
    file: Path = Path()

    @property
    def path(self) -> Path:
        return self.file


def available_documents() -> list[DocumentSource]:
    """Every document whose PDF exists on disk."""
    return [d for d in DOCUMENTS if d.path.exists()] + manual_documents()


def file_hash(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def short_label(title: str, ticker: str | None, doc_type: str | None) -> str:
    """Compact name for citations, e.g. 'iShares SXR8 KID' or 'Vanguard VUAA Factsheet'."""
    issuer = title.split()[0] if title else ""
    kind = {"kid": "KID", "factsheet": "Factsheet"}.get(doc_type or "", "")
    if not kind:
        return title
    return " ".join(x for x in (issuer, ticker, kind) if x)
