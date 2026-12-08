import pytest

from etf_copilot.cli import parse_tool_args


def test_key_value_arguments_are_typed():
    args = parse_tool_args(["monthly_amount_eur=200", "start=2015-01-01", "years=10"])
    assert args == {"monthly_amount_eur": 200, "start": "2015-01-01", "years": 10}


def test_json_argument_still_works():
    assert parse_tool_args(['{"ticker": "SXR8"}']) == {"ticker": "SXR8"}


def test_no_arguments():
    assert parse_tool_args([]) == {}


def test_bad_argument_exits():
    with pytest.raises(SystemExit):
        parse_tool_args(["oops"])


def test_logging_hides_library_info_but_keeps_warnings(caplog):
    import logging

    from etf_copilot.cli import _OwnInfoOnly

    f = _OwnInfoOnly()

    def rec(name, level):
        return logging.LogRecord(name, level, __file__, 1, "msg", None, None)

    assert not f.filter(rec("httpx", logging.INFO))
    assert not f.filter(rec("openai._base_client", logging.INFO))
    assert f.filter(rec("httpx", logging.WARNING))
    assert f.filter(rec("etf_copilot.agent.factory", logging.INFO))


def test_root_cause_unwraps_chained_errors():
    from etf_copilot.cli import _root_cause

    try:
        try:
            raise OSError("getaddrinfo failed")
        except OSError as inner:
            raise RuntimeError("Connection error.") from inner
    except RuntimeError as outer:
        assert _root_cause(outer) == "OSError: getaddrinfo failed"
