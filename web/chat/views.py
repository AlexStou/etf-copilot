"""Chat pages.

The page works without JavaScript (normal form posts), and HTMX upgrades it so a new answer
is added to the page without a reload.
"""

from __future__ import annotations

from django.http import HttpRequest, HttpResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views.decorators.http import require_http_methods, require_POST

from . import limits, services
from .charts import chart_for_message
from .models import Conversation, Message

MAX_QUESTION_LENGTH = 2000

SUGGESTIONS = [
    "If I invest €200 a month for 10 years, what range of results did history give?",
    "How much did the EUR/USD exchange rate help or hurt me since 2015?",
    "What was the worst crash for a euro investor and how long did recovery take?",
    "€150 a month since 2018 with a €1 fee per purchase: what would I have now?",
]


def _session_key(request: HttpRequest) -> str:
    if not request.session.session_key:
        request.session.save()
    return request.session.session_key


def _conversations(request: HttpRequest):
    return Conversation.objects.filter(session_key=_session_key(request))[:30]


def _sources(message) -> list[dict]:
    """Unique document pages returned by search_documents for this answer."""
    if message.role != Message.Role.ASSISTANT:
        return []
    seen, out = set(), []
    for call in message.tool_calls.all():
        if call.name != "search_documents" or call.failed:
            continue
        for r in call.result.get("results", []):
            key = (r.get("source"), r.get("page"))
            if key not in seen:
                seen.add(key)
                out.append(r)
    return out


def _with_charts(messages):
    """Attach chart data to assistant messages (skipped quietly if data isn't loaded)."""
    try:
        tools = services.get_tools()
    except LookupError:
        tools = None
    items = []
    for m in messages:
        chart = None
        if tools is not None and m.role == Message.Role.ASSISTANT and not m.is_error:
            chart = chart_for_message(m, tools)
        items.append(
            {"message": m, "chart": chart, "chart_id": f"chart-{m.pk}", "sources": _sources(m)}
        )
    return items


def index(request: HttpRequest) -> HttpResponse:
    return render(
        request,
        "chat/page.html",
        {
            "conversations": _conversations(request),
            "conversation": None,
            "items": [],
            "suggestions": SUGGESTIONS,
        },
    )


def conversation_detail(request: HttpRequest, pk) -> HttpResponse:
    conv = get_object_or_404(Conversation, pk=pk, session_key=_session_key(request))
    messages = conv.messages.prefetch_related("tool_calls")
    return render(
        request,
        "chat/page.html",
        {
            "conversations": _conversations(request),
            "conversation": conv,
            "items": _with_charts(messages),
            "suggestions": SUGGESTIONS,
        },
    )


@require_POST
def send(request: HttpRequest) -> HttpResponse:
    question = (request.POST.get("question") or "").strip()[:MAX_QUESTION_LENGTH]
    conv_id = request.POST.get("conversation_id")
    session = _session_key(request)
    client = limits.client_id(request)

    if conv_id:
        conv = get_object_or_404(Conversation, pk=conv_id, session_key=session)
        is_new = False
    elif question:
        conv = Conversation.objects.create(session_key=session, client_id=client)
        is_new = True
    else:
        return redirect("chat:index")

    target = reverse("chat:conversation", args=[conv.pk])
    if not question:
        return redirect(target)

    if conv.client_id != client:  # same browser, new network: count it there from now on
        conv.client_id = client
        conv.save(update_fields=["client_id"])
    refusal = limits.limit_message(client)
    user_msg, assistant_msg = services.run_turn(conv, question, refusal=refusal)

    is_htmx = request.headers.get("HX-Request") == "true"
    if not is_htmx:
        return redirect(target)
    if is_new:
        # First message: load the full conversation page so the sidebar and URL update.
        response = HttpResponse(status=204)
        response["HX-Redirect"] = target
        return response
    return render(
        request, "chat/_exchange.html", {"items": _with_charts([user_msg, assistant_msg])}
    )


@require_http_methods(["POST"])
def delete(request: HttpRequest, pk) -> HttpResponse:
    conv = get_object_or_404(Conversation, pk=pk, session_key=_session_key(request))
    conv.delete()
    return redirect("chat:index")
