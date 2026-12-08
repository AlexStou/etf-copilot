"""Central settings, read from environment variables (or a local .env file)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# The repository folder when run from source (pip install -e .). In the Docker image the
# package is installed normally, so the image sets ETF_COPILOT_HOME=/app instead.
PROJECT_ROOT = Path(os.getenv("ETF_COPILOT_HOME") or Path(__file__).resolve().parents[2])


@dataclass(frozen=True)
class EtfInfo:
    """Static facts about an ETF share class. Confirm them on the issuer's factsheet."""

    ticker: str
    name: str
    isin: str
    exchange: str
    currency: str
    ter: float  # total expense ratio per year, e.g. 0.0007 = 0.07%
    distribution: str  # "accumulating" or "distributing"
    yahoo_symbol: str


ETFS: dict[str, EtfInfo] = {
    "SXR8": EtfInfo(
        ticker="SXR8",
        name="iShares Core S&P 500 UCITS ETF USD (Acc)",
        isin="IE00B5BMR087",
        exchange="Xetra",
        currency="EUR",
        ter=0.0007,
        distribution="accumulating",
        yahoo_symbol="SXR8.DE",
    ),
    "VUAA": EtfInfo(
        ticker="VUAA",
        name="Vanguard S&P 500 UCITS ETF (USD) Accumulating",
        isin="IE00BFMXXD54",
        exchange="Xetra",
        currency="EUR",
        ter=0.0007,
        distribution="accumulating",
        yahoo_symbol="VUAA.DE",
    ),
}

DEFAULT_ETF = "SXR8"

# A real euro government bond ETF, used only to check the bond model (see validation).
BOND_ETF = EtfInfo(
    ticker="DBXN",
    name="Xtrackers II Eurozone Government Bond UCITS ETF 1C",
    isin="LU0290355717",
    exchange="Xetra",
    currency="EUR",
    ter=0.0015,
    distribution="accumulating",
    yahoo_symbol="DBXN.DE",
)


@dataclass(frozen=True)
class Settings:
    database_url: str = field(
        default_factory=lambda: os.getenv(
            "DATABASE_URL", f"sqlite:///{PROJECT_ROOT / 'data' / 'etf_copilot.db'}"
        )
    )
    fred_api_key: str | None = field(default_factory=lambda: os.getenv("FRED_API_KEY") or None)
    http_timeout: int = 30

    # LLM settings (see .env.example)
    llm_provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER") or "azure_openai")
    azure_openai_endpoint: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
    )
    azure_openai_api_key: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_API_KEY", "").strip()
    )
    azure_openai_api_version: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_API_VERSION") or "2024-10-21"
    )
    chat_deployment: str = field(
        default_factory=lambda: os.getenv("AZURE_OPENAI_CHAT_DEPLOYMENT") or "gpt-4.1-mini"
    )
    embedding_deployment: str = field(
        default_factory=lambda: (
            os.getenv("AZURE_OPENAI_EMBEDDING_DEPLOYMENT") or "text-embedding-3-small"
        )
    )
    # Optional. Leave empty for reasoning models such as gpt-5-mini, which only accept the default.
    llm_temperature: float | None = field(
        default_factory=lambda: float(v) if (v := os.getenv("LLM_TEMPERATURE")) else None
    )
    openai_api_key: str = field(default_factory=lambda: os.getenv("OPENAI_API_KEY", "").strip())


def get_settings() -> Settings:
    return Settings()
