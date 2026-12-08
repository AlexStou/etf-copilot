"""Django chat app tests. A scripted fake agent replaces Azure OpenAI."""

import pytest
from chat import services
from chat.models import Conversation, Message, ToolCall
from chat.templatetags.chat_extras import render_markdown
from django.urls import reverse

from etf_copilot.agent.agent import AgentReply, ToolCallRecord
from etf_copilot.agent.tools import EtfTools

pytestmark = pytest.mark.django_db


class FakeAgent:
    """Answers with a real tool call on the synthetic data, like the real agent would."""

    def __init__(self, tools: EtfTools, fail_with: Exception | None = None):
        self.tools = tools
        self.fail_with = fail_with
        self.calls = []

    def ask(self, question, history=None):
        self.calls.append((question, history))
        if self.fail_with:
            raise self.fail_with
        args = {"monthly_amount_eur": 100, "start": "2012-01-01"}
        result = self.tools.dca_backtest(**args)
        return AgentReply(
            text=f"**You invested €{result['total_invested']:,.0f}.**\n\n- point one",
            tool_calls=[ToolCallRecord("dca_backtest", args, result)],
        )


@pytest.fixture
def tools(synthetic_market, monkeypatch):
    t = EtfTools(synthetic_market)
    monkeypatch.setattr(services, "get_tools", lambda: t)
    return t


@pytest.fixture
def agent(tools, monkeypatch):
    fake = FakeAgent(tools)
    monkeypatch.setattr(services, "get_agent", lambda: fake)
    return fake


def test_index_shows_suggestions(client, tools):
    r = client.get(reverse("chat:index"))
    assert r.status_code == 200
    assert b"SXR8" in r.content and b"suggestion" in r.content


def test_first_message_creates_conversation_and_redirects(client, agent):
    r = client.post(
        reverse("chat:send"), {"question": "€100/month since 2012?"}, HTTP_HX_REQUEST="true"
    )
    conv = Conversation.objects.get()
    assert r.status_code == 204
    assert r["HX-Redirect"] == reverse("chat:conversation", args=[conv.pk])
    assert conv.title == "€100/month since 2012?"
    assert list(conv.messages.values_list("role", flat=True)) == ["user", "assistant"]
    call = ToolCall.objects.get()
    assert call.name == "dca_backtest" and call.result["total_invested"] > 0


def test_follow_up_returns_fragment_with_chart_and_history(client, agent):
    client.post(reverse("chat:send"), {"question": "first"})
    conv = Conversation.objects.get()
    r = client.post(
        reverse("chat:send"),
        {"question": "second", "conversation_id": conv.pk},
        HTTP_HX_REQUEST="true",
    )
    html = r.content.decode()
    assert r.status_code == 200
    assert "<strong>You invested" in html  # markdown rendered
    assert 'class="js-chart"' in html and "Portfolio value" in html  # chart data included
    assert "How this was calculated" in html
    # The second question was sent with the first exchange as history.
    _, history = agent.calls[1]
    assert [h["role"] for h in history] == ["user", "assistant"]


def test_conversation_page_lists_messages(client, agent):
    client.post(reverse("chat:send"), {"question": "hello there"})
    conv = Conversation.objects.get()
    r = client.get(reverse("chat:conversation", args=[conv.pk]))
    assert r.status_code == 200 and b"hello there" in r.content


def test_other_sessions_cannot_see_a_conversation(client, agent):
    other = Conversation.objects.create(session_key="someone-else")
    assert client.get(reverse("chat:conversation", args=[other.pk])).status_code == 404
    assert client.post(reverse("chat:delete", args=[other.pk])).status_code == 404


def test_agent_errors_become_friendly_messages(client, tools, monkeypatch):
    from etf_copilot.agent.llm import LlmConfigError

    fake = FakeAgent(tools, fail_with=LlmConfigError("Set AZURE_OPENAI_API_KEY"))
    monkeypatch.setattr(services, "get_agent", lambda: fake)
    client.post(reverse("chat:send"), {"question": "hi"})
    msg = Message.objects.get(role="assistant")
    assert msg.is_error and "not configured" in msg.content


def test_empty_question_is_ignored(client, agent):
    client.post(reverse("chat:send"), {"question": "   "})
    assert Message.objects.count() == 0


def test_delete_conversation(client, agent):
    client.post(reverse("chat:send"), {"question": "hi"})
    conv = Conversation.objects.get()
    client.post(reverse("chat:delete", args=[conv.pk]))
    assert Conversation.objects.count() == 0


def test_markdown_from_the_model_is_sanitised():
    html = render_markdown('**ok** <script>alert(1)</script> <a href="x" onclick="y">l</a>')
    assert "<strong>ok</strong>" in html
    assert "<script>" not in html and "onclick" not in html


def test_range_chart_from_outcome_tool(tools):
    from chat.charts import chart_for_message

    conv = Conversation.objects.create(session_key="s")
    msg = Message.objects.create(conversation=conv, role="assistant", content="x")
    result = tools.dca_outcome_range(monthly_amount_eur=100, years=5)
    ToolCall.objects.create(
        message=msg,
        order=0,
        name="dca_outcome_range",
        arguments={"monthly_amount_eur": 100, "years": 5},
        result=result,
    )
    chart = chart_for_message(msg, tools)
    assert chart["type"] == "bar" and chart["reference"] == result["total_invested"]


def test_broken_tool_call_does_not_break_chart(tools):
    from chat.charts import chart_for_message

    conv = Conversation.objects.create(session_key="s")
    msg = Message.objects.create(conversation=conv, role="assistant", content="x")
    ToolCall.objects.create(
        message=msg,
        order=0,
        name="dca_backtest",
        arguments={"start": "2012-01-01"},
        result={"ok": 1},
    )
    assert chart_for_message(msg, tools) is None


def test_history_is_limited():
    conv = Conversation.objects.create(session_key="s")
    for i in range(20):
        Message.objects.create(conversation=conv, role="user", content=str(i))
    hist = conv.history_for_llm(max_messages=4)
    assert [h["content"] for h in hist] == ["16", "17", "18", "19"]


def test_title_is_shortened():
    assert services.title_from("a " * 100).endswith("...")
    assert len(services.title_from("a " * 100)) <= 60


def test_document_sources_are_listed_under_the_answer(client, tools, monkeypatch):
    class DocAgent:
        def ask(self, question, history=None):
            result = {
                "results": [
                    {"source": "iShares factsheet", "page": 1, "url": "https://x/a.pdf"},
                    {"source": "iShares factsheet", "page": 1, "url": "https://x/a.pdf"},
                    {"source": "Vanguard factsheet", "page": 2, "url": None},
                ]
            }
            return AgentReply(
                text="The fee is 0.07% [iShares factsheet, p. 1].",
                tool_calls=[ToolCallRecord("search_documents", {"query": "fee"}, result)],
            )

    monkeypatch.setattr(services, "get_agent", lambda: DocAgent())
    client.post(reverse("chat:send"), {"question": "fee?"})
    conv = Conversation.objects.get()
    html = client.get(reverse("chat:conversation", args=[conv.pk])).content.decode()
    assert html.count("iShares factsheet, p. 1</a>") == 1  # de-duplicated, linked
    assert "Vanguard factsheet, p. 2</span>" in html  # no URL: plain label


# --------------------------------------------------------------------- deployment features


def test_health_check_answers_any_host(client):
    r = client.get("/healthz", HTTP_HOST="10.0.0.7")  # Azure probes use the container IP
    assert r.status_code == 200 and r.content == b"ok"


def test_visitor_hourly_limit_stops_calling_the_model(client, agent, settings):
    settings.CHAT_LIMIT_PER_HOUR = 2
    for q in ("one", "two", "three"):
        client.post(reverse("chat:send"), {"question": q})
    assert len(agent.calls) == 2  # the third question never reached the model
    last = Message.objects.filter(role="assistant").order_by("-created_at", "-id").first()
    assert last.is_error and "per hour" in last.content


def test_hourly_limit_follows_the_ip_not_the_cookie(client, agent, settings):
    from django.test import Client

    settings.CHAT_LIMIT_PER_HOUR = 1
    client.post(reverse("chat:send"), {"question": "one"}, REMOTE_ADDR="1.2.3.4")
    fresh_browser = Client()  # cookies cleared, same address
    fresh_browser.post(reverse("chat:send"), {"question": "two"}, REMOTE_ADDR="1.2.3.4")
    other_visitor = Client()
    other_visitor.post(reverse("chat:send"), {"question": "three"}, REMOTE_ADDR="5.6.7.8")
    assert [q for q, _ in agent.calls] == ["one", "three"]


def test_daily_limit_covers_the_whole_site(client, agent, settings):
    from django.test import Client

    settings.CHAT_LIMIT_PER_DAY = 1
    client.post(reverse("chat:send"), {"question": "one"}, REMOTE_ADDR="1.1.1.1")
    Client().post(reverse("chat:send"), {"question": "two"}, REMOTE_ADDR="2.2.2.2")
    assert len(agent.calls) == 1
    assert "daily" in Message.objects.filter(is_error=True).get().content


def test_client_ip_uses_the_address_added_by_azure():
    from chat.limits import client_ip
    from django.test import RequestFactory

    request = RequestFactory().get("/", HTTP_X_FORWARDED_FOR="6.6.6.6, 203.0.113.9")
    assert client_ip(request) == "203.0.113.9"  # the first entry can be faked by the visitor


def test_raw_ip_is_never_stored(client, agent):
    client.post(reverse("chat:send"), {"question": "hi"}, REMOTE_ADDR="198.51.100.4")
    conv = Conversation.objects.get()
    assert conv.client_id and "198.51" not in conv.client_id
