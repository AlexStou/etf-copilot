"""Agent loop tests with a scripted fake LLM: no API key or network needed."""

import json
from types import SimpleNamespace

import pytest

from etf_copilot.agent.agent import EtfAgent
from etf_copilot.agent.llm import LlmConfigError, make_client
from etf_copilot.agent.tools import EtfTools
from etf_copilot.config import Settings


def tool_call(call_id, name, args):
    return SimpleNamespace(
        id=call_id, function=SimpleNamespace(name=name, arguments=json.dumps(args))
    )


def response(content=None, tool_calls=None):
    msg = SimpleNamespace(content=content, tool_calls=tool_calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=msg)])


class FakeClient:
    """Returns scripted responses in order and records every request."""

    def __init__(self, responses):
        self.responses = list(responses)
        self.requests = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append(kwargs)
        return self.responses.pop(0)


def test_plain_answer_without_tools(synthetic_market):
    client = FakeClient([response(content="Hello")])
    reply = EtfAgent(client, "m", EtfTools(synthetic_market)).ask("hi")
    assert reply.text == "Hello" and reply.tool_calls == []
    first = client.requests[0]["messages"]
    assert first[0]["role"] == "system" and "Today is" in first[0]["content"]


def test_tool_result_is_sent_back_to_the_model(synthetic_market):
    client = FakeClient(
        [
            response(
                tool_calls=[
                    tool_call(
                        "c1", "dca_backtest", {"monthly_amount_eur": 100, "start": "2012-01-01"}
                    )
                ]
            ),
            response(content="You would have about X."),
        ]
    )
    reply = EtfAgent(client, "m", EtfTools(synthetic_market)).ask("€100/month since 2012?")
    assert reply.text == "You would have about X."
    assert [c.name for c in reply.tool_calls] == ["dca_backtest"]
    assert reply.tool_calls[0].result["total_invested"] > 0

    second = client.requests[1]["messages"]
    assert second[-2]["role"] == "assistant" and second[-2]["tool_calls"][0]["id"] == "c1"
    assert second[-1]["role"] == "tool" and second[-1]["tool_call_id"] == "c1"
    assert json.loads(second[-1]["content"])["total_invested"] > 0


def test_tool_errors_go_back_to_the_model(synthetic_market):
    client = FakeClient(
        [
            response(tool_calls=[tool_call("c1", "risk_stats", {"start": "2090-01-01"})]),
            response(content="No data for that period."),
        ]
    )
    reply = EtfAgent(client, "m", EtfTools(synthetic_market)).ask("risk in 2090?")
    assert "error" in reply.tool_calls[0].result
    assert reply.text == "No data for that period."


def test_round_limit_ends_with_an_answer_from_what_was_gathered(synthetic_market):
    loop = [response(tool_calls=[tool_call(f"c{i}", "get_data_coverage", {})]) for i in range(3)]
    client = FakeClient([*loop, response(content="Here is what I found so far.")])
    reply = EtfAgent(client, "m", EtfTools(synthetic_market), max_tool_rounds=3).ask("?")
    assert reply.stopped_early and len(reply.tool_calls) == 3
    assert reply.text == "Here is what I found so far."
    last = client.requests[-1]
    assert "tools" not in last  # the final turn cannot call tools again
    assert "limit" in last["messages"][-1]["content"]


def test_temperature_is_omitted_by_default(synthetic_market):
    client = FakeClient([response(content="ok")])
    EtfAgent(client, "m", EtfTools(synthetic_market)).ask("hi")
    assert "temperature" not in client.requests[0]


def test_rejected_temperature_is_dropped_and_retried(synthetic_market):
    class StrictModel(FakeClient):
        def _create(self, **kwargs):
            if "temperature" in kwargs:
                self.requests.append(kwargs)
                raise ValueError("Unsupported value: 'temperature' does not support 0.2")
            return super()._create(**kwargs)

    client = StrictModel([response(content="ok"), response(content="again")])
    agent = EtfAgent(client, "m", EtfTools(synthetic_market), temperature=0.2)
    assert agent.ask("hi").text == "ok"
    assert agent.ask("hi").text == "again"  # second question goes straight through
    assert ["temperature" in r for r in client.requests] == [True, False, False]


def test_other_errors_are_not_swallowed(synthetic_market):
    class Broken(FakeClient):
        def _create(self, **kwargs):
            raise ValueError("quota exceeded")

    with pytest.raises(ValueError, match="quota"):
        EtfAgent(Broken([]), "m", EtfTools(synthetic_market), temperature=0.2).ask("hi")


def test_placeholder_env_values_are_rejected():
    s = Settings(
        azure_openai_endpoint="https://<your-resource>.openai.azure.com/",
        azure_openai_api_key="<the key>",
    )
    with pytest.raises(LlmConfigError, match="AZURE_OPENAI_ENDPOINT.*AZURE_OPENAI_API_KEY"):
        make_client(s)


def test_valid_azure_settings_build_a_client():
    s = Settings(
        azure_openai_endpoint="https://example.openai.azure.com/",
        azure_openai_api_key="abc123",
        chat_deployment="gpt-4.1-mini",
    )
    client, model = make_client(s)
    assert model == "gpt-4.1-mini" and hasattr(client.chat.completions, "create")
