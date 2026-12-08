import inspect
import json

import pytest

from etf_copilot.agent.tools import TOOL_SCHEMAS, EtfTools


def test_every_schema_matches_a_function(synthetic_market):
    registry = EtfTools(synthetic_market).registry()
    names = {s["function"]["name"] for s in TOOL_SCHEMAS}
    assert names == set(registry)

    for schema in TOOL_SCHEMAS:
        fn = registry[schema["function"]["name"]]
        params = inspect.signature(fn).parameters
        props = schema["function"]["parameters"].get("properties", {})
        required = schema["function"]["parameters"].get("required", [])
        assert set(props) <= set(params), f"{fn.__name__}: schema has unknown arguments"
        for name in required:
            assert params[name].default is inspect.Parameter.empty


def test_tool_call_returns_json_with_notes(synthetic_market):
    tools = EtfTools(synthetic_market)
    out = json.loads(
        tools.call("dca_backtest", '{"monthly_amount_eur": 100, "start": "2012-01-01"}')
    )
    assert out["total_invested"] > 0
    assert any("estimated" in n for n in out["notes"])  # synthetic data has missing dividends


def test_tool_errors_are_returned_not_raised(synthetic_market):
    tools = EtfTools(synthetic_market)
    assert "error" in json.loads(tools.call("no_such_tool", "{}"))
    assert "error" in json.loads(tools.call("risk_stats", '{"start": "2050-01-01"}'))
    assert "error" in json.loads(tools.call("dca_backtest", '{"start": "2012-01-01"}'))
    assert "error" in json.loads(tools.call("risk_stats", "not json"))


def test_tool_results_are_json_serialisable(synthetic_market):
    tools = EtfTools(synthetic_market)
    calls = {
        "get_data_coverage": {},
        "get_etf_info": {"ticker": "SXR8"},
        "risk_stats": {"start": "2011-01-01", "measure": "total_return", "currency_code": "USD"},
        "dca_outcome_range": {"monthly_amount_eur": 100, "years": 5},
        "currency_effect": {"start": "2011-01-01"},
    }
    for name, args in calls.items():
        out = json.loads(tools.call(name, args))
        assert "error" not in out, (name, out)


def test_model_receives_percentages_not_fractions(synthetic_market):
    from etf_copilot.agent.tools import as_percentages

    assert as_percentages({"return_in_usd": 3.6419, "start": "2015-01-01"}) == {
        "return_in_usd_percent": 364.19,
        "start": "2015-01-01",
    }
    assert as_percentages({"gain_pct": 0.5, "currency_impact_pct_points": 0.0419}) == {
        "gain_percent": 50.0,
        "currency_impact_percentage_points": 4.19,
    }
    # Nested values, lists and money amounts
    out = as_percentages(
        {
            "rolling_12m": {"best_return": 0.38986},
            "years": [{"gap": -0.0172}],
            "total_invested": 24000.0,
        }
    )
    assert out == {
        "rolling_12m": {"best_return_percent": 38.99},
        "years": [{"gap_percent": -1.72}],
        "total_invested": 24000.0,
    }

    tools = EtfTools(synthetic_market)
    sent = json.loads(tools.call("currency_effect", {"start": "2011-01-01"}))
    assert "return_in_usd_percent" in sent and "return_in_usd" not in sent
    direct = tools.currency_effect(start="2011-01-01")  # Python callers keep fractions
    assert sent["return_in_usd_percent"] == pytest.approx(direct["return_in_usd"] * 100, abs=0.01)
