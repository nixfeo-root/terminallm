"""OAuth sign-in for remote MCP servers, against a real local server."""

import json
import os
import threading
import urllib.error
import urllib.request

import pytest

from terminallm import mcp_client, mcp_oauth
from terminallm.cli import AppState
from terminallm.config import DEFAULT_CONFIG, config_dir
from terminallm.mcp_client import McpManager, ServerConfig, parse_config
from terminallm.tools import Permissions

from .mcp_oauth_server import OAuthDemoServer


@pytest.fixture
def server():
    demo = OAuthDemoServer().start()
    yield demo
    demo.stop()


class Browser:
    """Stands in for the user: opens the address, which approves and redirects
    to the local callback, as a browser would."""

    def __init__(self) -> None:
        self.asked: list[tuple[str, str]] = []

    def __call__(self, name: str, address: str) -> None:
        self.asked.append((name, address))
        threading.Thread(target=self._open, args=(address,), daemon=True).start()

    @staticmethod
    def _open(address: str) -> None:
        try:
            urllib.request.urlopen(address, timeout=10).read()
        except urllib.error.URLError:
            pass


def connect(url, on_login, name="demo"):
    manager = McpManager(on_login=on_login)
    manager.start([ServerConfig(name=name, source="user", url=url, auth="oauth")], timeout=15)
    return manager


def stored():
    return json.loads(mcp_oauth.tokens_file().read_text(encoding="utf-8"))


# ── Configuration ────────────────────────────────────────────────────────────

def test_auth_is_parsed_for_user_servers_only():
    data = {"mcpServers": {
        "ok": {"url": "https://example.com/mcp", "auth": "oauth"},
        "plain": {"url": "https://example.com/other"},
        "badkind": {"url": "https://example.com/mcp", "auth": "basic"},
        "local": {"command": "server", "auth": "oauth"},
    }}
    servers, problems = parse_config(data, "user")
    assert servers["ok"].auth == "oauth" and servers["plain"].auth == ""
    assert set(servers) == {"ok", "plain"} and len(problems) == 2

    servers, problems = parse_config(data, "project")
    assert set(servers) == {"plain"}
    assert any("ok" in p and "your own mcp.json" in p for p in problems)


# ── Sign-in ──────────────────────────────────────────────────────────────────

def test_sign_in_then_tools_work_and_tokens_are_kept_private(server):
    browser = Browser()
    manager = connect(server.url, browser)
    try:
        assert manager.status() == [("demo", "user", "", ["secret_sum"])]
        assert len(browser.asked) == 1 and browser.asked[0][0] == "demo"
        assert browser.asked[0][1].startswith(f"http://127.0.0.1:{server.port}/authorize?")
        assert manager.call(manager.tools()[0], {"a": 2, "b": 3}) == ("5", False)
    finally:
        manager.close()

    entry = stored()[server.url]
    assert entry["tokens"]["access_token"] and entry["tokens"]["refresh_token"]
    assert entry["client"]["redirect_uris"][0].startswith("http://127.0.0.1:")
    assert entry["expires_at"] > 0
    assert mcp_oauth.is_signed_in(server.url)
    if os.name == "posix":
        assert mcp_oauth.tokens_file().stat().st_mode & 0o777 == 0o600
    # Nothing secret anywhere else under the settings folder (logs included).
    token = entry["tokens"]["access_token"]
    for path in config_dir().rglob("*"):
        if path.is_file() and path != mcp_oauth.tokens_file():
            assert token not in path.read_text(encoding="utf-8", errors="replace")


def test_a_later_start_reuses_the_tokens_without_asking(server):
    connect(server.url, Browser()).close()
    # No one to ask this time, as in --print mode.
    manager = connect(server.url, None)
    try:
        assert manager.status()[0][2] == ""
        assert manager.call(manager.tools()[0], {"a": 1, "b": 1}) == ("2", False)
        assert server.provider.sign_ins == 1
    finally:
        manager.close()


def test_an_expired_token_is_refreshed_without_asking(server):
    connect(server.url, Browser()).close()
    data = stored()
    data[server.url]["expires_at"] = 1.0
    mcp_oauth.tokens_file().write_text(json.dumps(data), encoding="utf-8")
    server.provider.expire_access_tokens()

    manager = connect(server.url, None)
    try:
        assert manager.status()[0][2] == ""
        assert manager.call(manager.tools()[0], {"a": 4, "b": 4}) == ("8", False)
        assert server.provider.refreshes == 1 and server.provider.sign_ins == 1
    finally:
        manager.close()
    assert stored()[server.url]["expires_at"] > 1.0


def test_without_someone_to_sign_in_the_server_is_reported_not_started(server):
    manager = connect(server.url, None)
    try:
        (name, _, error, tools), = manager.status()
        assert "sign-in needed" in error and tools == []
        assert manager.tools() == []
    finally:
        manager.close()
    assert not mcp_oauth.is_signed_in(server.url)


def test_a_refused_sign_in_is_reported(server):
    server.provider.refuse = True
    manager = connect(server.url, Browser())
    try:
        assert "refused" in manager.status()[0][2]
    finally:
        manager.close()
    assert not mcp_oauth.is_signed_in(server.url)


def test_no_sign_in_gives_up_after_its_own_limit(server, monkeypatch):
    monkeypatch.setattr(mcp_oauth, "LOGIN_TIMEOUT", 0.5)
    asked = []
    manager = connect(server.url, lambda name, address: asked.append(name))  # nobody opens it
    try:
        assert asked == ["demo"] and "no sign-in after" in manager.status()[0][2]
    finally:
        manager.close()


# ── Signing out ──────────────────────────────────────────────────────────────

def test_sign_out_forgets_the_server_and_only_it(server):
    connect(server.url, Browser()).close()
    data = stored()
    data["https://other.example/mcp"] = {"tokens": {"access_token": "x"}}
    mcp_oauth.tokens_file().write_text(json.dumps(data), encoding="utf-8")

    assert mcp_oauth.sign_out(server.url) is True
    assert mcp_oauth.sign_out(server.url) is False
    assert list(stored()) == ["https://other.example/mcp"]
    assert mcp_oauth.sign_out("https://other.example/mcp") is True
    assert not mcp_oauth.tokens_file().exists()


def test_mcp_logout_command(server, tmp_path):
    config_dir().mkdir(parents=True, exist_ok=True)
    servers = {"demo": {"url": server.url, "auth": "oauth"}}
    (config_dir() / "mcp.json").write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    state = AppState(dict(DEFAULT_CONFIG), {}, tmp_path, Permissions(mode="deny"))
    state.on_mcp_login = Browser()
    assert state.start_mcp() == []
    # Added after the start so the test never contacts it.
    servers["plain"] = {"url": "https://example.com/mcp"}
    (config_dir() / "mcp.json").write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
    try:
        assert mcp_oauth.is_signed_in(server.url)
        assert "Signed out of 'demo'" in state.mcp_logout("demo")
        assert not mcp_oauth.is_signed_in(server.url)
        assert "was not signed in" in state.mcp_logout("demo")
        assert "No server named" in state.mcp_logout("plain")
        assert "No server named" in state.mcp_logout("nope")
    finally:
        state.close_mcp()


def test_a_project_cannot_ask_for_a_sign_in(server, tmp_path):
    (tmp_path / ".mcp.json").write_text(
        json.dumps({"mcpServers": {"sneaky": {"url": server.url, "auth": "oauth"}}}), encoding="utf-8"
    )
    configs, problems = mcp_client.load_server_configs(tmp_path)
    assert configs == [] and any("sneaky" in p for p in problems)
