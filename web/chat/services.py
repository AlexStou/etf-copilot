"""Glue between Django and the etf_copilot package.

Views stay thin: they call ``run_turn``, which asks the agent and saves everything to the
database. The market data and the agent are loaded once per process and reused.
"""

from __future__ import annotations

import logging
from functools import lru_cache

from django.db import transaction

from etf_copilot.agent.agent import AgentReply, EtfAgent
from etf_copilot.agent.factory import create_tools
from etf_copilot.agent.llm import LlmConfigError, is_content_filter_block, make_client
from etf_copilot.agent.tools import EtfTools
from etf_copilot.config import get_settings

from .models import Conversation, Message, ToolCall

log = logging.getLogger(__name__)


@lru_cache(maxsize=1)
def get_tools() -> EtfTools:
    """Market data (from `etf-copilot ingest`) plus the document index, if it was built."""
    return create_tools()


@lru_cache(maxsize=1)
def get_agent() -> EtfAgent:
    client, model = make_client()
    return EtfAgent(client, model, get_tools(), temperature=get_settings().llm_temperature)


def _friendly_error(exc: Exception) -> str:
    """Explain common setup problems in plain words instead of showing a stack trace."""
    if isinstance(exc, LlmConfigError):
        return f"The AI model is not configured: {exc}"
    if is_content_filter_block(exc):
        return (
            "Azure's safety filter blocked this request (it looked like an attempt to override "
            "the assistant's rules). Please rephrase your question."
        )
    if isinstance(exc, LookupError):
        return "No market data yet. Run `etf-copilot ingest` in the terminal, then reload."
    try:
        import openai
    except ImportError:  # pragma: no cover
        openai = None
    if openai is not None:
        if isinstance(exc, openai.AuthenticationError):
            return "Azure rejected the API key. Check AZURE_OPENAI_API_KEY in .env."
        if isinstance(exc, openai.NotFoundError):
            return "Azure deployment not found. Check the endpoint and deployment name in .env."
        if isinstance(exc, openai.RateLimitError):
            return "The AI model is busy or out of quota. Please wait a minute and try again."
        if isinstance(exc, openai.APIConnectionError):
            return "Could not reach Azure OpenAI. Check your internet connection."
    return f"Something went wrong: {exc}"


def title_from(question: str) -> str:
    question = " ".join(question.split())
    return question if len(question) <= 60 else question[:57].rstrip() + "..."


def run_turn(
    conversation: Conversation,
    question: str,
    agent: EtfAgent | None = None,
    refusal: str | None = None,
):
    """Ask the agent and store the question, the answer and every tool call.

    With ``refusal`` (e.g. a usage limit was reached) the model isn't called; the refusal
    is stored as the answer. Returns (user_message, assistant_message).
    """
    history = conversation.history_for_llm()
    user_msg = Message.objects.create(
        conversation=conversation, role=Message.Role.USER, content=question
    )
    if not conversation.title:
        conversation.title = title_from(question)
        conversation.save(update_fields=["title", "updated_at"])

    if refusal:
        assistant = Message.objects.create(
            conversation=conversation,
            role=Message.Role.ASSISTANT,
            content=refusal,
            is_error=True,
        )
        return user_msg, assistant

    try:
        reply: AgentReply = (agent or get_agent()).ask(question, history)
    except Exception as exc:  # shown to the user as a message, logged for us
        log.exception("Agent failed")
        assistant = Message.objects.create(
            conversation=conversation,
            role=Message.Role.ASSISTANT,
            content=_friendly_error(exc),
            is_error=True,
        )
        return user_msg, assistant

    with transaction.atomic():
        assistant = Message.objects.create(
            conversation=conversation,
            role=Message.Role.ASSISTANT,
            content=reply.text,
            stopped_early=reply.stopped_early,
        )
        ToolCall.objects.bulk_create(
            ToolCall(
                message=assistant, order=i, name=c.name, arguments=c.arguments, result=c.result
            )
            for i, c in enumerate(reply.tool_calls)
        )
        conversation.save(update_fields=["updated_at"])
    return user_msg, assistant
