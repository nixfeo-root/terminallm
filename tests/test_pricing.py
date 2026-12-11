"""Costs: computed only from the prices the user wrote, never guessed."""
import json

import pytest

from terminallm import cli, doctor, pricing
from terminallm.cli import AppState
from terminallm.config import DEFAULT_CONFIG, config_dir, load_config, save_config
from terminallm.tools import Permissions

PRICE = {"input": 3.0, "output": 15.0, "cache_read": 0.3, "cache_write": 3.75}
USAGE = {"inputTokens": 1_000_000, "outputTokens": 100_000,
         "cacheReadInputTokens": 2_000_000, "cacheWriteInputTokens": 400_000}


def shown(capsys) -> str:
    captured = capsys.readouterr()
    return " ".join((captured.out + captured.err).split())


def test_cost_uses_each_price_per_million_tokens():
    assert pricing.cost(USAGE, PRICE) == pytest.approx(3.0 + 1.5 + 0.6 + 1.5)
    assert pricing.cost({}, PRICE) == 0


def test_cached_tokens_without_their_own_price_count_as_input():
    assert pricing.cost(USAGE, {"input": 3.0, "output": 15.0}) == pytest.approx(3.0 + 1.5 + 6.0 + 1.2)


@pytest.mark.parametrize("raw, problem", [
    ([1, 2], "must be an object"),
    ({"m": 3}, 'prices for "m": must be an object'),
    ({"m": {"input": 1}}, '"output" is missing'),
    ({"m": {"input": "3", "output": 1}}, '"input" must be a number'),
    ({"m": {"input": -1, "output": 1}}, '"input" must be a number'),
    ({"m": {"input": True, "output": 1}}, '"input" must be a number'),
    ({"m": {"input": 1, "output": 1, "cache": 1}}, "unknown key cache"),
])
def test_a_wrong_entry_is_reported_and_never_used(raw, problem):
    prices, problems = pricing.parse_prices(raw)
    assert prices == {}
    assert len(problems) == 1 and problem in problems[0]


def test_good_entries_are_kept_next_to_a_wrong_one():
    prices, problems = pricing.parse_prices({"good": {"input": 1, "output": 2}, "bad": {"input": 1}})
    assert prices == {"good": {"input": 1.0, "output": 2.0}}
    assert len(problems) == 1
    assert pricing.parse_prices(None) == ({}, [])


def test_session_cost_adds_priced_models_and_names_the_others():
    by_model = {"a": {"inputTokens": 1_000_000}, "b": {"outputTokens": 10}, "unused": {}}
    assert pricing.session_cost(by_model, {"a": PRICE}) == (pytest.approx(3.0), ["b"])
    assert pricing.session_cost(by_model, {}) == (None, ["a", "b"])
    assert pricing.session_cost({}, {"a": PRICE}) == (None, [])


@pytest.mark.parametrize("amount, text", [(0, "$0.00"), (0.00426, "$0.0043"), (0.5, "$0.50"), (12.345, "$12.35")])
def test_format_cost(amount, text):
    assert pricing.format_cost(amount) == text


def test_prices_survive_saving_and_loading_the_settings():
    cfg = dict(DEFAULT_CONFIG, prices={"test.model": PRICE})
    save_config(cfg)
    assert load_config()["prices"] == {"test.model": PRICE}


def state_for(make_client, tmp_path, script, prices):
    client, runtime = make_client(script)
    cfg = dict(DEFAULT_CONFIG, model_id="test.model", memory_enabled=False, compact_threshold=0, prices=prices)
    state = AppState(cfg, {}, tmp_path, Permissions(mode="deny"))
    state.client = state.agent.client = client
    return state


def test_turn_line_and_usage_show_the_cost_when_the_model_has_a_price(make_client, tmp_path, capsys):
    usage = {"inputTokens": 200_000, "outputTokens": 10_000}
    state = state_for(make_client, tmp_path, [([{"text": "hi"}], "end_turn", usage)], {"test.model": PRICE})

    cli.run_turn("hello", state, cli.PrintEvents())
    assert "200,000 tokens in · 10,000 out · about $0.75" in shown(capsys)

    cli.handle_command("/usage", state, cli.PrintEvents())
    out = shown(capsys)
    assert "Session: 200,000 tokens in · 10,000 out · about $0.75" in out
    assert "To see costs" not in out


def test_without_a_price_no_cost_is_shown_and_usage_says_how_to_add_one(make_client, tmp_path, capsys):
    state = state_for(make_client, tmp_path, [([{"text": "hi"}], "end_turn")], {})

    cli.run_turn("hello", state, cli.PrintEvents())
    assert "$" not in shown(capsys)

    cli.handle_command("/usage", state, cli.PrintEvents())
    out = shown(capsys)
    assert "about $" not in out
    assert "To see costs, add your prices for test.model" in out and '"prices"' in out


def test_cost_follows_the_model_used_for_each_call(make_client, tmp_path, capsys):
    usage = {"inputTokens": 1_000_000, "outputTokens": 0}
    script = [([{"text": "one"}], "end_turn", usage), ([{"text": "two"}], "end_turn", usage)]
    state = state_for(make_client, tmp_path, script, {"test.model": PRICE})

    cli.send("first", state, cli.PrintEvents())
    state.client.model_id = "other.model"  # what /model does, with the same fake behind it
    cli.send("second", state, cli.PrintEvents())
    shown(capsys)

    assert state.agent.usage_by_model == {
        "test.model": {"inputTokens": 1_000_000}, "other.model": {"inputTokens": 1_000_000},
    }
    cli.handle_command("/usage", state, cli.PrintEvents())
    out = shown(capsys)
    assert "2,000,000 tokens in · 0 out · about $3.00" in out
    assert "The cost leaves out other.model: no price set for it." in out


def test_a_wrong_price_is_named_by_usage_and_by_doctor(make_client, tmp_path, capsys):
    state = state_for(make_client, tmp_path, [([{"text": "hi"}], "end_turn")], {"test.model": {"input": 3}})
    cli.send("hello", state, cli.PrintEvents())
    shown(capsys)
    cli.handle_command("/usage", state, cli.PrintEvents())
    out = shown(capsys)
    assert '"output" is missing' in out and "not used" in out and "about $" not in out

    config_dir().mkdir(parents=True, exist_ok=True)
    (config_dir() / "config.json").write_text(json.dumps({"prices": {"test.model": {"input": 3}}}))
    check = doctor._settings()
    assert check.status == doctor.WARN and '"output" is missing' in check.advice
