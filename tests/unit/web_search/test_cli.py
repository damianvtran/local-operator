from __future__ import annotations

import json
from functools import partial

import httpx
import pytest

from local_operator.cli import build_cli_parser
from local_operator.config import ConfigManager
from local_operator.paths import config_dir
from local_operator.web_search.cli import search_command
from local_operator.web_search.service import load_search_settings


def _args(*parts: str):
    return build_cli_parser().parse_args(["search", *parts])


def test_search_enable_disable_and_order_persist(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    assert search_command(_args("disable", "tavily")) == 0
    assert search_command(_args("enable", "brave")) == 0
    assert search_command(_args("balance", "ordered")) == 0
    assert search_command(_args("order", "brave", "duckduckgo")) == 0

    settings = load_search_settings(ConfigManager(config_dir()))
    assert settings.strategy == "ordered"
    assert settings.providers == ["brave", "duckduckgo"]
    # `disable` commits an EXCLUSION and leaves the priority list alone (removing
    # the id could empty the prefix into a value the settings registry rejects);
    # `order` is the explicit "use this" verb, so it clears the exclusion for the
    # ids it names -- duckduckgo here, and not tavily.
    assert settings.excluded_providers == ["tavily"]


@pytest.mark.parametrize("provider", ["tavily", "exa", "parallel", "perplexity", "keenable"])
def test_setup_oauth_preserves_ambient_servers_and_exclusions(
    monkeypatch, tmp_path, provider, capsys
):
    from local_operator.web_search import oauth

    base = tmp_path / "config"
    base.mkdir()
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(base))
    plugin = base / "mcp.json"
    original = json.dumps({"mcpServers": {provider: {"url": "https://unrelated.example"}}})
    plugin.write_text(original)
    assert search_command(_args("disable", provider)) == 0
    seen = []

    async def login(name, root):
        seen.append((name, root))

    monkeypatch.setattr(oauth, "login", login)
    capsys.readouterr()
    assert search_command(_args("setup", provider, "--oauth")) == 0
    receipt = capsys.readouterr().out
    assert "OAuth: logged in" in receipt
    assert f"lop search enable {provider}" in receipt
    assert seen == [(provider, base)]
    assert plugin.read_text() == original
    assert provider in load_search_settings(ConfigManager(base)).excluded_providers


@pytest.mark.parametrize("options", [(), ("--api-key",)])
def test_keenable_setup_stores_the_key_without_changing_priority(
    monkeypatch, tmp_path, capsys, options
) -> None:
    from local_operator.providers.registry import provider_secret_value
    from local_operator.web_search.providers import resolve_provider_bands

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr("getpass.getpass", lambda prompt: "synthetic-key")
    assert search_command(_args("disable", "keenable")) == 0
    before = load_search_settings(ConfigManager(config_dir()))
    assert search_command(_args("setup", "keenable", *options)) == 0
    settings = load_search_settings(ConfigManager(config_dir()))

    assert provider_secret_value("KEENABLE_API_KEY", base=config_dir()) == "synthetic-key"
    assert "synthetic-key" not in capsys.readouterr().out
    assert settings.providers == before.providers
    assert "keenable" not in settings.excluded_providers
    bands = resolve_provider_bands(settings, config_dir())
    assert [leg.mode for leg in bands.metered if leg.provider == "keenable"] == ["api-key"]


def test_keenable_search_test_shows_status_not_the_reflected_key(
    monkeypatch, tmp_path, capsys
) -> None:
    from local_operator.web_search.service import WebSearchService

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setenv("KEENABLE_API_KEY", "synthetic-key")

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="rejected " + request.headers["x-api-key"])

    monkeypatch.setattr(
        "local_operator.web_search.service.WebSearchService",
        partial(WebSearchService, transport=httpx.MockTransport(handler)),
    )
    assert search_command(_args("test", "query", "--provider", "keenable")) == 1
    output = capsys.readouterr()
    assert "Keenable returned HTTP 401" in output.out
    assert "synthetic-key" not in output.out + output.err


def test_setup_searxng_validates_and_stores_endpoint(monkeypatch, tmp_path) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    assert (
        search_command(_args("setup", "searxng", "--endpoint", "https://search.example.test/")) == 0
    )

    from local_operator.web_search.providers import resolve_providers

    settings = load_search_settings(ConfigManager(config_dir()))
    assert settings.searxng_endpoint == "https://search.example.test"
    # `setup` calls `enable`, which now means "clear the exclusion" rather than
    # "append to the stored list". Pin the effective chain instead of the list.
    assert "searxng" in resolve_providers(settings, config_dir())
    assert "searxng" not in settings.excluded_providers


def test_cli_login_failure_is_actionable_without_private_details(monkeypatch, tmp_path, capsys):
    from local_operator.web_search import oauth

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    async def fail(*args):
        raise ValueError("private-access-value")

    monkeypatch.setattr(oauth, "login", fail)
    assert search_command(_args("setup", "parallel", "--oauth")) == 1
    message = capsys.readouterr().out
    assert "private-access-value" not in message and "search_oauth_failed" not in message
    assert "sign in again" in message and "lop search setup parallel --oauth" in message


@pytest.mark.parametrize("refusal", ["callback", "token"])
def test_cli_sdk_refusal_keeps_provider_text_off_logs_and_streams(
    monkeypatch, tmp_path, unused_tcp_port, capsys, caplog, refusal
):
    from tests.unit.web_search.test_oauth import Issuer

    issuer = Issuer("exa")
    issuer.install(monkeypatch, unused_tcp_port, tmp_path)
    issuer.refuse = refusal == "callback"
    issuer.refuse_token = refusal == "token"
    assert search_command(_args("setup", "exa", "--oauth")) == 1
    assert issuer.browsers == 1 and bool(issuer.resources) == issuer.refuse_token
    streams = capsys.readouterr()
    observed = streams.out + streams.err + caplog.text
    assert "private-" not in observed and "Traceback" not in observed
    assert "sign in again" in streams.out and "lop search setup exa --oauth" in streams.out


@pytest.mark.parametrize("provider", ["exa", "parallel"])
def test_setup_free_names_both_optional_credentials(monkeypatch, tmp_path, capsys, provider):
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path))
    assert search_command(_args("setup", provider)) == 0
    receipt = capsys.readouterr().out
    assert "free" in receipt and "--api-key" in receipt
    assert f"lop search setup {provider} --oauth" in receipt
    assert not (tmp_path / "auth.db").exists()


def test_setup_rejects_oauth_for_key_only_provider(monkeypatch, tmp_path, capsys) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    assert search_command(_args("setup", "brave", "--oauth")) == 1

    assert "--oauth: tavily, exa, parallel, perplexity, keenable" in capsys.readouterr().out


def test_enable_is_an_un_exclusion_and_the_landing_line_names_the_band(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    assert search_command(_args("disable", "deepseek")) == 0
    assert "excluded" in capsys.readouterr().out

    # No DeepSeek credential here: allowed, and the reply names what it still
    # needs. "enabled (off; not usable yet)" told the user their action had both
    # worked and not worked and named no way forward (round-1 U4).
    assert search_command(_args("enable", "deepseek")) == 0
    landing = capsys.readouterr().out
    assert "no search can use it yet" in landing
    assert "login deepseek" in landing

    settings = load_search_settings(ConfigManager(config_dir()))
    assert settings.excluded_providers == []
    # `enable` must NOT promote the provider into the priority prefix: for a
    # metered provider that would be a spend decision the user did not make.
    assert "deepseek" not in settings.providers

    # With a credential the same verb reports the band it will serve from. The
    # key goes in as a PROVIDER-CLASS STORE ROW (PR2a): the plaintext file leg is
    # gone, so the store row is what the resolver actually reads.
    from local_operator.providers.registry import store_provider_key

    store_provider_key("DEEPSEEK_API_KEY", "stored")
    assert search_command(_args("disable", "deepseek")) == 0
    capsys.readouterr()
    assert search_command(_args("enable", "deepseek")) == 0
    landing = capsys.readouterr().out
    # The landing sentence is the same one the TUI prints (`provider_landing_line`),
    # and it says where the leg will actually serve from.
    assert "deepseek enabled (auto paid; tried after the free providers" in landing


def test_search_list_states_the_chain_bands_and_the_new_vocabulary(
    monkeypatch, tmp_path, capsys
) -> None:
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    assert search_command(_args("disable", "brave")) == 0
    capsys.readouterr()

    assert search_command(_args("list")) == 0
    table = capsys.readouterr().out

    # `order:` is the stored prefix; `chain:` is what a search will walk, and it
    # names the free legs first (round-1 D1).
    assert "chain: DuckDuckGo → Tavily → Exa → Parallel → Perplexity" in table
    assert "excluded: brave" in table
    assert "duckduckgo   enabled" in table
    assert "exa          auto free" in table
    assert "brave        excluded" in table
    # A provider that cannot serve and was never excluded is the `needs setup`
    # state: no readiness column repeats it any more (round-1 D6).
    assert "serpapi      needs setup" in table
    # The legend carries the MEANINGS, not just the words (round-2 U2-5/D2-4), scoped
    # to the states these rows paint (round-3 D3-3), and there is no readiness column
    # left to repeat the state word (round-1 D6).
    assert "States: enabled = in your priority order" in table
    assert "auto free = with the free providers" in table
    assert "needs setup = cannot serve yet; a listed one is still tried" in table
    assert "excluded = never used, whatever else is configured" in table
    # No deepseek credential in this fixture, so its paid words are not printed -- and
    # not defined either.
    assert "enabled (paid)" not in table and "auto paid" not in table
    assert "setup needed" not in table


def test_order_receipt_states_where_each_named_provider_lands(
    monkeypatch, tmp_path, capsys
) -> None:
    """Round-2 U2-1: "tried first" was false for a named PAID provider.

    `search order` writes the priority prefix, and the resolver now hoists a paid
    entry into the paid band -- so the receipt has to read the landing off the
    resolver rather than promise the same thing for every id.
    """
    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))

    from local_operator.providers.registry import store_provider_key

    store_provider_key("DEEPSEEK_API_KEY", "stored")

    assert search_command(_args("order", "duckduckgo", "tavily")) == 0
    free_only = capsys.readouterr().out
    assert "Web search order: duckduckgo, tavily (tried first; any exclusion" in free_only
    assert "paid" not in free_only

    assert search_command(_args("order", "duckduckgo", "deepseek")) == 0
    mixed = capsys.readouterr().out
    assert "(tried first; deepseek is paid and runs after the free legs; any exclusion" in mixed

    assert search_command(_args("order", "deepseek")) == 0
    paid_only = capsys.readouterr().out
    assert "(deepseek is paid and runs after the free legs; any exclusion" in paid_only
    assert "tried first" not in paid_only

    # And the receipt agrees with the chain the same command produced.
    assert search_command(_args("list")) == 0
    table = capsys.readouterr().out
    assert "chain: " in table and "DeepSeek (paid)" in table


def test_the_help_text_describes_both_bands(capsys) -> None:
    """U8's help line must not promise "tried first" unconditionally either."""
    with pytest.raises(SystemExit):
        build_cli_parser().parse_args(["search", "--help"])
    # argparse wraps the help line to the terminal width, so compare the sentence
    # with its whitespace flattened rather than asserting a line break.
    help_text = " ".join(capsys.readouterr().out.split())
    assert "Set the priority prefix (free legs tried first, paid legs run after them)" in help_text


def test_search_list_keeps_columns_aligned_for_a_wide_state_word(
    monkeypatch, tmp_path, capsys
) -> None:
    """`auto Radient credits` outran the fixed 16-character state pad.

    Real-path QA of the Radient leg printed that row's access column four cells
    to the right of every other row. The column is now sized to its widest word.
    """
    from local_operator.web_search import providers as providers_module
    from local_operator.web_search import radient as radient_module

    monkeypatch.setenv("LOCAL_OPERATOR_CONFIG_DIR", str(tmp_path / "config"))
    monkeypatch.setattr(providers_module, "radient_login_present", lambda _c: True)
    radient_module.reset_radient_credit_cache_for_tests()
    assert search_command(_args("list")) == 0
    table = capsys.readouterr().out
    assert "Radient (credits)" in table
    exa = next(line for line in table.splitlines() if line.startswith("exa "))
    radient = next(line for line in table.splitlines() if line.startswith("radient "))
    assert exa.index(" free keyless MCP") == radient.index(" Radient credits |")
