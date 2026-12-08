"""Create the LLM client from settings.

Azure OpenAI and OpenAI share the same Python SDK and chat-completions interface, so the
agent code does not change when switching provider: only LLM_PROVIDER in .env does.
"""

from __future__ import annotations

from etf_copilot.config import Settings, get_settings


class LlmConfigError(RuntimeError):
    """Raised when .env is missing values the chosen provider needs."""


def _looks_like_placeholder(value: str) -> bool:
    return not value or "<" in value or ">" in value


def make_client(settings: Settings | None = None):
    """Return (client, model_name) for the configured provider."""
    s = settings or get_settings()
    from openai import AzureOpenAI, OpenAI  # imported here so analytics work without it

    if s.llm_provider == "azure_openai":
        problems = []
        if _looks_like_placeholder(s.azure_openai_endpoint):
            problems.append("AZURE_OPENAI_ENDPOINT")
        elif not s.azure_openai_endpoint.startswith("https://"):
            problems.append("AZURE_OPENAI_ENDPOINT (must start with https://)")
        if _looks_like_placeholder(s.azure_openai_api_key):
            problems.append("AZURE_OPENAI_API_KEY")
        if problems:
            raise LlmConfigError(
                "Set these in your .env file (real values, no < > brackets): " + ", ".join(problems)
            )
        client = AzureOpenAI(
            azure_endpoint=s.azure_openai_endpoint,
            api_key=s.azure_openai_api_key,
            api_version=s.azure_openai_api_version,
            max_retries=4,  # transient network errors are retried with backoff
        )
        # With Azure, "model" is the name of YOUR deployment, not the model family.
        return client, s.chat_deployment

    if s.llm_provider == "openai":
        if _looks_like_placeholder(s.openai_api_key):
            raise LlmConfigError("Set OPENAI_API_KEY in your .env file")
        return OpenAI(api_key=s.openai_api_key, max_retries=4), s.chat_deployment

    raise LlmConfigError(f"Unknown LLM_PROVIDER {s.llm_provider!r} (use azure_openai or openai)")


def make_embedder(settings: Settings | None = None):
    """Embedding model for document search, using the same provider settings as the chat."""
    from etf_copilot.rag.embeddings import AzureEmbedder

    s = settings or get_settings()
    client, _ = make_client(s)
    model = s.embedding_deployment
    return AzureEmbedder(client, model)


def is_content_filter_block(exc: BaseException) -> bool:
    """True if Azure OpenAI's content filter (e.g. jailbreak detection) refused the request."""
    text = str(exc).lower()
    return "content_filter" in text or "content management policy" in text
