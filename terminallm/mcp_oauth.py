"""OAuth sign-in for remote MCP servers declared with "auth": "oauth".

The MCP SDK runs the OAuth flow (discovery, client registration, PKCE, token
refresh). This module gives it what it needs from us:

- a place to keep tokens: ~/.terminallm/mcp-tokens.json, owner-only, keyed by
  server URL so a renamed or re-pointed entry never sends a token elsewhere;
- a way to ask the user to sign in: show the address, wait for the browser to
  come back on a local address (127.0.0.1).

Token values are never printed or logged.
"""

from __future__ import annotations

import asyncio
import json
import os
import socket
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import parse_qs, urlsplit

from .config import config_dir

LOGIN_TIMEOUT = 300  # seconds the user has to sign in
CALLBACK_PATH = "/callback"
CLIENT_NAME = "TerminaLLM"
_lock = threading.Lock()

_DONE_PAGE = (
    "<!doctype html><meta charset='utf-8'><title>TerminaLLM</title>"
    "<body style='font-family:sans-serif;margin:3em'><h2>{title}</h2><p>{text}</p></body>"
)


class LoginRequired(Exception):
    """A sign-in is needed and nobody is there to do it."""


def tokens_file() -> Path:
    return config_dir() / "mcp-tokens.json"


# ── The file ─────────────────────────────────────────────────────────────────

def _read() -> dict:
    try:
        data = json.loads(tokens_file().read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return {}


def _write(data: dict) -> None:
    path = tokens_file()
    if not data:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".json.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    os.replace(tmp, path)


def _entry(url: str) -> dict:
    entry = _read().get(url)
    return entry if isinstance(entry, dict) else {}


def _update(url: str, **fields: Any) -> None:
    with _lock:
        data = _read()
        entry = data.get(url) if isinstance(data.get(url), dict) else {}
        data[url] = {**entry, **fields}
        _write(data)


def is_signed_in(url: str) -> bool:
    return isinstance(_entry(url).get("tokens"), dict)


def sign_out(url: str) -> bool:
    """Forget the tokens and the client registration for this server.
    Returns False when there was nothing to forget."""
    with _lock:
        data = _read()
        if url not in data:
            return False
        del data[url]
        _write(data)
        return True


class FileTokenStorage:
    """The SDK's TokenStorage, kept in the tokens file for one server URL."""

    def __init__(self, url: str):
        self.url = url

    async def get_tokens(self):
        from mcp.shared.auth import OAuthToken

        return _load(OAuthToken, _entry(self.url).get("tokens"))

    async def set_tokens(self, tokens) -> None:
        expires_at = time.time() + tokens.expires_in if tokens.expires_in else None
        _update(self.url, tokens=tokens.model_dump(mode="json", exclude_none=True), expires_at=expires_at)

    async def get_client_info(self):
        from mcp.shared.auth import OAuthClientInformationFull

        return _load(OAuthClientInformationFull, _entry(self.url).get("client"))

    async def set_client_info(self, client_info) -> None:
        _update(self.url, client=client_info.model_dump(mode="json", exclude_none=True))

    def expires_at(self) -> Optional[float]:
        value = _entry(self.url).get("expires_at")
        return float(value) if isinstance(value, (int, float)) else None

    def redirect_port(self) -> Optional[int]:
        """The local port the stored client registration was made with."""
        client = _entry(self.url).get("client")
        uris = client.get("redirect_uris") if isinstance(client, dict) else None
        try:
            return urlsplit(str(uris[0])).port if uris else None
        except (ValueError, TypeError, IndexError):
            return None


def _load(model, raw):
    if not isinstance(raw, dict):
        return None
    try:
        return model.model_validate(raw)
    except ValueError:
        return None  # damaged entry: behave as if signed out


# ── Sign-in ──────────────────────────────────────────────────────────────────

def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class CallbackListener:
    """Waits on 127.0.0.1:port for the browser to come back from the sign-in."""

    def __init__(self) -> None:
        self._server: Optional[asyncio.AbstractServer] = None
        self._done: asyncio.Future = asyncio.get_running_loop().create_future()

    @classmethod
    async def start(cls, port: int) -> "CallbackListener":
        from mcp.client.auth import OAuthFlowError

        listener = cls()
        try:
            listener._server = await asyncio.start_server(listener._handle, "127.0.0.1", port)
        except OSError as e:
            raise OAuthFlowError(f"cannot listen on 127.0.0.1:{port} for the sign-in ({e})") from None
        return listener

    def close(self) -> None:
        if self._server is not None:
            self._server.close()
            self._server = None

    async def result(self, timeout: Optional[float] = None):
        """What the redirect carried, as the SDK wants it."""
        from mcp.client.auth import OAuthFlowError
        from mcp.shared.auth import AuthorizationCodeResult

        timeout = LOGIN_TIMEOUT if timeout is None else timeout
        try:
            query = await asyncio.wait_for(self._done, timeout)
        except asyncio.TimeoutError:
            raise OAuthFlowError(f"no sign-in after {int(timeout)}s") from None
        finally:
            self.close()
        if not query.get("code"):
            reason = query.get("error_description") or query.get("error") or "no authorization code"
            raise OAuthFlowError(f"the sign-in was refused: {str(reason)[:200]}")
        return AuthorizationCodeResult(code=query["code"], state=query.get("state"), iss=query.get("iss"))

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            line = await asyncio.wait_for(reader.readline(), 10)
            parts = line.decode("latin-1").split()
            target = urlsplit(parts[1]) if len(parts) >= 2 and parts[0] == "GET" else None
            if target is None or target.path != CALLBACK_PATH:
                writer.write(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                return
            query = {k: v[0] for k, v in parse_qs(target.query).items()}
            if query.get("code"):
                page = _DONE_PAGE.format(title="Signed in", text="You can close this tab and go back to the terminal.")
            else:
                page = _DONE_PAGE.format(title="Sign-in failed", text="Go back to the terminal for details.")
            body = page.encode("utf-8")
            writer.write(
                b"HTTP/1.1 200 OK\r\nContent-Type: text/html; charset=utf-8\r\n"
                + f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode("ascii") + body
            )
            if not self._done.done():
                self._done.set_result(query)
        except (OSError, asyncio.TimeoutError, ValueError):
            pass
        finally:
            try:
                await writer.drain()
                writer.close()
            except OSError:
                pass


def make_auth(
    name: str, url: str,
    on_login: Optional[Callable[[str, str], None]],
    on_done: Optional[Callable[[], None]] = None,
):
    """An httpx auth handler for this server. `on_login(name, address)` shows the
    user where to sign in; without it a needed sign-in fails with LoginRequired.
    `on_done()` is called when the wait for the browser ends, however it ends."""
    from mcp.client.auth import OAuthClientProvider
    from mcp.shared.auth import OAuthClientMetadata

    storage = FileTokenStorage(url)
    port = storage.redirect_port() or _free_port()

    listening: list[CallbackListener] = []

    async def show(address: str) -> None:
        if on_login is None:
            raise LoginRequired(
                "sign-in needed: start terminallm without --print once to sign in to this server"
            )
        # Listen first: the browser may come back at once if a session is still open there.
        listening.append(await CallbackListener.start(port))
        on_login(name, address)

    async def callback() -> Any:
        try:
            return await listening.pop().result()
        finally:
            if on_done is not None:
                on_done()

    provider = OAuthClientProvider(
        server_url=url,
        client_metadata=OAuthClientMetadata(
            client_name=CLIENT_NAME,
            redirect_uris=[f"http://127.0.0.1:{port}{CALLBACK_PATH}"],
            grant_types=["authorization_code", "refresh_token"],
            response_types=["code"],
            token_endpoint_auth_method="none",
        ),
        storage=storage,
        redirect_handler=show,
        callback_handler=callback,
    )
    # The SDK only knows a token's lifetime when it has just received it. Give
    # it the stored expiry, so an old token is refreshed instead of triggering
    # a whole new sign-in.
    provider.context.token_expiry_time = storage.expires_at()
    return provider
