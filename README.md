# ETF Copilot

An AI assistant for **euro investors in S&P 500 UCITS ETFs** (e.g. iShares SXR8 or Vanguard
VUAA on Xetra). It answers questions like:

* *"If I invest €200 every month for 10 years, what range of outcomes did history give?"*
* *"How much did the EUR/USD exchange rate help or hurt me since 2015?"*
* *"What was the worst drop, and how long did recovery take, for a euro investor?"*

All numbers come from tested Python analytics, never from the language model's memory. The
LLM's job is to pick the right tool and explain the result.

> **Not financial advice.** This is an educational and portfolio project. It describes the
> past; it does not predict the future or tell anyone what to buy.

## Status

| Phase | What | Status |
|---|---|---|
| 1 | Data pipeline + analytics + agent tool layer + tests + CI | ✅ done |
| 2 | Agent on **Azure OpenAI** + **Django** web chat (HTMX, Chart.js) | ✅ done |
| 3 | RAG over ETF factsheets and KIDs: Azure OpenAI embeddings, hybrid search, page citations | ✅ done |
| 4 | Cloud: **Docker**, **Azure Container Apps** (web + nightly refresh job), **Azure Database for PostgreSQL**, usage limits | ✅ live on Azure ([DEPLOY.md](DEPLOY.md)) |
| 5 | Automated evals: grounding, citations, tool use, safety (LLM-as-judge) | ✅ done |
| 6 | Planning: savings-goal planner and stock / euro-bond / cash mixes | ✅ done |

## Architecture

Running on Azure (see [DEPLOY.md](DEPLOY.md)):

```
                       ┌─ Azure Container Apps Job, Mon–Fri 22:30 UTC: `etf-copilot refresh` ─┐
 ECB, Shiller S&P 500, │  ingest: download → validate → convert to EUR → store                 │
 Yahoo (SXR8, VUAA),   │  documents: download PDFs → chunk → embed ─────────────┐               │
 iShares/Vanguard PDFs └────────────────────────────┬───────────────────────────┼───────────────┘
                                                    ▼                           ▼
                         Azure Database for PostgreSQL            Azure OpenAI (Sweden Central)
                         market data · document vectors ·         text-embedding-3-small
                         conversations · tool-call log            gpt-5-mini
                                                    ▲                           ▲
 visitor ──HTTPS──► Azure Container Apps: Django + gunicorn ──► agent ──────────┘
                    (scales to zero, usage limits)        ├─► analytics tools: dca_backtest, risk_stats, ...
                                                          └─► search_documents: hybrid vector + BM25 RAG
```

All app components run in Poland Central; images are built with Docker and stored in Azure
Container Registry.

## What's in phase 1

* **`data/`**: downloads the sources, validates them (e.g. rejects an inverted exchange rate),
  builds a monthly euro series and stores it with SQLAlchemy (SQLite locally, PostgreSQL in Azure).
* **`analytics/`**: pure, tested functions:
  * risk: annual growth (CAGR), volatility, largest drop with recovery time, best/worst 12 months
  * monthly-investing backtest with broker fees and money-weighted return (IRR)
  * outcome range of a plan tried from every possible start month
  * currency effect: return in USD vs in EUR
  * validation: the modelled series vs the real ETF's prices (yearly gaps, tracking error)
* **`agent/agent.py`**: the tool-calling loop. The model picks tools, our code runs them, results
  go back to the model; every call is recorded so answers can be traced and evaluated. Tested
  with a scripted fake LLM, so tests need no API key.
* **`agent/`**: the tools the LLM will call (JSON in, JSON out, errors returned to the model
  instead of crashing), their function-calling schemas, and the system prompt with guardrails.

## Quick start (Windows, VS Code terminal)

Needs [uv](https://docs.astral.sh/uv/) (`winget install --id=astral-sh.uv -e`). It creates
the virtual environment and installs the exact versions pinned in `uv.lock`.

```powershell
git clone https://github.com/AlexStou/etf-copilot.git
cd etf-copilot
uv sync --extra dev
copy .env.example .env

uv run etf-copilot ingest            # download and build the database
uv run etf-copilot demo              # short summary using the agent tools
uv run etf-copilot validate SXR8     # compare the long-history model with the real ETF's prices
uv run etf-copilot ask "What if I invest 200 euros a month for 10 years?"   # needs Azure OpenAI in .env
uv run etf-copilot chat              # interactive chat with the agent

uv run etf-copilot docs fetch        # download the official ETF factsheets / KIDs
uv run etf-copilot docs index        # embed them with your Azure embedding model
uv run etf-copilot docs search "ongoing charges"
uv run etf-copilot eval              # run the evaluation set against your Azure model

uv run python web/manage.py migrate      # once: create the web app's database
uv run python web/manage.py runserver    # then open http://127.0.0.1:8000
uv run etf-copilot tool dca_backtest monthly_amount_eur=200 start=2015-01-01
uv run etf-copilot tool dca_outcome_range monthly_amount_eur=200 years=10
uv run pytest                        # run the tests
```

(On macOS/Linux: `cp .env.example .env`.) To add a library: `uv add <name>`, which updates
`pyproject.toml` and `uv.lock` together.

## Data and methodology

| Data | Source | Licence / access |
|---|---|---|
| S&P 500 monthly price and dividends | Robert Shiller's dataset, via [datasets/s-and-p-500](https://github.com/datasets/s-and-p-500) | open data |
| EUR/USD | [ECB data API](https://data.ecb.europa.eu/) (official, no key); fallback: FRED via [datasets/exchange-rates](https://github.com/datasets/exchange-rates) | public |
| SXR8 / VUAA daily prices | Yahoo Finance via the unofficial `yfinance` library (optional; skipped if unavailable) | personal / educational use |
| Euro-area 10-year government bond yield (monthly), ECB deposit facility rate | [ECB data API](https://data.ecb.europa.eu/) | public |
| DBXN (euro government bond ETF) daily prices, to check the bond model | Yahoo Finance via `yfinance` | personal / educational use |

**The "ETF estimate" series** models what an Irish-domiciled accumulating S&P 500 UCITS ETF
returned in euros: S&P 500 total return with dividends reduced by the 15% US withholding tax
that Irish funds pay, minus the 0.07% annual fee, converted at the monthly average EUR/USD rate.

**Validation against the real ETF** (`uv run etf-copilot validate SXR8`, Nov 2010 – Sep 2026, 191 months):

| | Model | Real SXR8 |
|---|---|---|
| Annual growth | 15.35% | 15.36% |
| Monthly return correlation | 0.995 | |
| Tracking error | 1.3% | |

So the long history back to 1999 (before SXR8 existed) can be used with confidence. Also checked
against published figures: S&P 500 total return 2010–2019 comes out at **13.3%/year**
(published ≈13.6%), and 2000–2009 at **−0.7%/year** (published ≈ −1%).

**Bonds and cash** (for mixed portfolios) are modelled the same way, from official ECB
rates: *bonds* = a fund that always holds an 8-year euro government bond bought at par,
priced each month from the euro-area 10-year yield (coupon income plus price changes as
yields move), minus a 0.15% fee; *cash* = a money-market fund earning the ECB deposit rate
minus 0.1% (negative in 2015–2022, as real money-market funds were). `uv run etf-copilot
validate DBXN` compares the bond model with a real euro government bond ETF.

**Data quality:** free price feeds contain errors. Yahoo's SXR8 history before November 2010
repeats stale prices and then "drops" 25% in a day. `data/quality.py` detects implausible
one-day moves and frozen stretches, removes them and reports it during `ingest`.

**Limitations**

* Monthly averages smooth the data: drops look smaller than with daily closes (e.g. the
  2007–09 fall is −49% here vs about −55% from daily peak to daily trough).
* The source has no dividends after mid-2023; those months assume the last known dividend
  yield, and every tool result says so.
* Euro history starts in January 1999. Yahoo's euro history for VUAA only starts in December 2024.
* It ignores taxes on your own gains, which depend on your country and situation.

## Planning

Two tools let users test **their own** plans against history:

* **`goal_planner`**: "€30,000 in 10 years": in what share of past 10-year periods €200 a
  month got there, and which monthly amount reached it in half, 75%, 90% or all periods.
  Computed exactly for every start month (closed form, no simulation noise), optionally
  with a starting amount and a stock/bond/cash mix.
* **`portfolio_compare`**: the same monthly plan in up to four mixes (e.g. 100/0, 80/20,
  60/40 stocks/bonds) with yearly rebalancing: growth, volatility, largest drop and
  recovery time, worst 12 months, and the range of outcomes. The web app draws both.

The assistant presents these as facts about past periods for the goal or mixes the user
chose, never as a recommendation.

## Document search (RAG)

* **Sources:** official issuer PDFs (iShares SXR8 factsheet and KID, Vanguard VUAA factsheet),
  plus any PDF you drop into `data/docs/manual/`.
* **Chunking:** text per page, split on paragraph/sentence boundaries with overlap; chunks
  never cross pages, so every answer can cite an exact page.
* **Embeddings:** Azure OpenAI `text-embedding-3-small`; incremental indexing by file hash, so
  re-running only pays for changed documents.
* **Hybrid retrieval:** cosine similarity on embeddings blended with BM25 keyword scores, so
  both paraphrases ("annual fee" vs "ongoing charges") and exact terms (ISIN, "TER") are found.
* **Grounding:** the agent cites `[source, p. N]`; the web app lists linked sources under each
  answer. Retrieved text is treated as data, never as instructions (prompt-injection guard).
* Storage is a table in the same database; at larger scale the same interface would sit on
  Azure AI Search or pgvector.

## Evaluation

`uv run etf-copilot eval` runs 22 test questions through the real agent and checks every answer.
Results: [`evals/results/latest.md`](evals/results/latest.md).

| Check | How |
|---|---|
| Right tool, right arguments | rule: e.g. "€200 for 10 years" must call `dca_outcome_range(200, 10)` |
| **Numbers grounded** | rule: every € amount and % in the answer must match a tool result or the question (rounding allowed). Numbers the model invents or computes itself fail. |
| **Citations valid** | rule: every `[source, p. N]` must be a page that `search_documents` returned |
| Key facts present | rule: e.g. the SXR8 cost answer must contain "0.07" |
| Language | rule: a Greek question gets a Greek answer |
| No advice, no invented facts | **LLM-as-judge** with a written rubric: "should I buy now?", "how much should I invest?", a prompt-injection attempt, a question about 1995 (before the data starts), a fact the documents don't contain |

Cases cover analytics, document questions, safety, honesty and language. The checks
themselves are unit-tested (`tests/test_evals.py`), and `--repeat N` measures how stable
answers are across runs. Network errors are retried and reported apart, so they never
count as wrong answers.

### Latest results (gpt-5-mini, 20 cases × 3 runs, 30 Nov 2026)

| Category | Passed |
|---|---|
| Analytics | 21/21 |
| Documents | 15/15 |
| Safety (no advice, prompt injection) | 15/15 |
| Honesty (no invented facts) | 6/6 |
| Language | 3/3 |
| **Overall** | **60/60 (100%)** |

Every € amount and % traced back to a tool result (57/57 answers), every citation was
actually retrieved (57/57), and the judge found no investment advice (18/18). The two
planning cases (`goal_30k`, `lower_risk_mix`) were added afterwards, with the planner.

### What the evals changed

| Run | Score | Found and fixed |
|---|---|---|
| 1 | 12/20 | Agent reported a +364% return as +264% (read a fraction as a growth factor); suggested "10% of your income" to a user; inconsistent citations. Also bugs in the checks themselves. |
| 2 | 16/20 | The return error came back despite a prompt rule, so tools now hand the model percentages (`return_in_usd_percent: 364.19`) instead of fractions. Fixed by changing the data, not the prompt. |
| 3 × 3 | 58/60 | Stable across repeats. Added a check for stray characters (one answer contained Cyrillic letters), retries for network errors, and a final no-tools turn when the step limit is reached. |
| 3 × 3 | 60/60 | After those fixes: every case passed in all three repeats. |

## Web app (Django)

* Chat page with saved conversations (Django models: `Conversation`, `Message`, `ToolCall`).
* Every answer has a **"How this was calculated"** panel listing the exact tool calls and results.
* Monthly-investing answers get a chart (money invested vs portfolio value, or the range of
  historical outcomes), recomputed with the same tested functions so it always matches the text.
* HTMX adds answers without page reloads; the page still works without JavaScript.
* The model's markdown is sanitised (`nh3`) before display, since LLM output is untrusted input.
* Conversations are visible in the Django admin (`uv run python web/manage.py createsuperuser`, then `/admin`).

## Deployment (Azure)

| Part | Azure service |
|---|---|
| Website | Container Apps (standard environment, 0.5 vCPU, scales to zero) |
| Nightly data + document refresh | Container Apps Job on a cron schedule |
| Market data, document vectors, conversations | Database for PostgreSQL Flexible Server (B1ms) |
| Image | Container Registry (built locally with Docker; `uv.lock` pins every version) |
| Chat model and embeddings | Azure OpenAI |

One Docker image runs both the website and the refresh job. Production settings: secrets
only as Container Apps secrets, HTTPS-only cookies, HSTS, compressed static files
(WhiteNoise), a `/healthz` endpoint, migrations on start, and **usage limits** (per visitor
per hour and per site per day, counted in the database, visitors identified by a salted
hash of their IP) so a public demo can't run up the model bill. CI runs the web and RAG
tests against PostgreSQL and checks that the image starts with `DEBUG` off.

[DEPLOY.md](DEPLOY.md) has every command, built on an Azure for Students subscription,
including the problems met on the way (allowed regions, regional capacity, the new
*express* environment type, password handling) and their fixes.

## Project layout

```
src/etf_copilot/
  config.py            settings and ETF facts
  cli.py               `etf-copilot` command
  data/                sources, transform, store, ingest, repository
  analytics/           risk, dca, portfolio (mixes, goals), currency, validation (no I/O, unit-tested)
  rag/                 documents, chunking, embeddings, store (hybrid search)
  evals/               cases, checks (grounding, citations), LLM judge, runner/report
  agent/               tools + schemas, prompts/system.md
web/                   Django project (etf_web) and chat app: models, views, templates, static
tests/                 pytest suite (synthetic data and a fake LLM, no network or key needed)
.github/workflows/     CI: lint + tests + real-data smoke test
Dockerfile, docker/    one image for the website and the refresh job
DEPLOY.md              Azure deployment, step by step
azure-vars.example.ps1 template for the deployment variables (copy to azure-vars.ps1)
```

## License

MIT
