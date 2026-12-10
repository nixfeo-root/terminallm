"""Fetching a web page for the web_fetch tool (standard library only).

Safety: only http(s); every host, including each redirect hop, must resolve
to public addresses, so the model cannot be steered to localhost, a private
network or a cloud metadata endpoint. (A host could still change its DNS
answer between the check and the connection; the approval prompt is the
other safeguard.)
"""

from __future__ import annotations

import ipaddress
import socket
import urllib.error
import urllib.request
from html.parser import HTMLParser
from urllib.parse import urljoin, urlsplit

from . import __version__

MAX_BYTES = 2_000_000
MAX_REDIRECTS = 5
TIMEOUT = 20
USER_AGENT = f"TerminaLLM/{__version__} (+https://terminallm.com)"
_TEXT_TYPES = ("text/", "application/json", "application/xml", "application/xhtml+xml", "application/javascript")


class FetchError(Exception):
    pass


def split_url(url: str) -> tuple[str, str]:
    """Validate a URL. Returns (normalised url, host)."""
    parts = urlsplit(url.strip())
    if parts.scheme not in ("http", "https"):
        raise FetchError("only http and https URLs can be fetched.")
    if not parts.hostname:
        raise FetchError(f"not a valid URL: {url}")
    if parts.username or parts.password:
        raise FetchError("URLs with embedded credentials are refused.")
    return parts.geturl(), parts.hostname.lower()


def check_literal_host(host: str) -> None:
    """Refuse hosts that are non-public by their spelling alone (no DNS lookup),
    so the user is not asked to approve a fetch that is certain to be refused."""
    if host == "localhost" or host.endswith(".localhost"):
        raise FetchError(f"host '{host}' is a non-public address; refused.")
    try:
        ip = ipaddress.ip_address(host.strip("[]").split("%")[0])
    except ValueError:
        return
    if not ip.is_global:
        raise FetchError(f"host '{host}' is a non-public address; refused.")


def check_public_host(host: str) -> None:
    try:
        infos = socket.getaddrinfo(host, None)
    except socket.gaierror as e:
        raise FetchError(f"cannot resolve host '{host}': {e}") from None
    for info in infos:
        ip = ipaddress.ip_address(info[4][0].split("%")[0])
        if not ip.is_global:
            raise FetchError(f"host '{host}' resolves to a non-public address; refused.")


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *args, **kwargs):  # handled by hand, to check each hop
        return None


class _TextExtractor(HTMLParser):
    _SKIP = {"script", "style", "noscript", "svg", "template", "head"}
    _BLOCK = {"p", "div", "br", "li", "tr", "h1", "h2", "h3", "h4", "h5", "h6", "section",
              "article", "header", "footer", "pre", "blockquote", "table", "ul", "ol"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []
        self.title = ""
        self._skip = 0
        self._in_title = False

    def handle_starttag(self, tag, attrs):
        if tag == "title":
            self._in_title = True
        elif tag in self._SKIP:
            self._skip += 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "title":
            self._in_title = False
        elif tag in self._SKIP and self._skip:
            self._skip -= 1
        elif tag in self._BLOCK:
            self.parts.append("\n")

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip:
            self.parts.append(data)


def html_to_text(html: str) -> str:
    parser = _TextExtractor()
    try:
        parser.feed(html)
        parser.close()
    except Exception:  # noqa: BLE001 - malformed pages still yield what was parsed
        pass
    lines = [" ".join(line.split()) for line in "".join(parser.parts).splitlines()]
    out: list[str] = []
    for line in lines:
        if line or (out and out[-1]):
            out.append(line)
    body = "\n".join(out).strip()
    title = " ".join(parser.title.split())
    return f"Title: {title}\n\n{body}" if title else body


def fetch(url: str, allow_private: bool = False) -> tuple[str, str]:
    """GET a page. Returns (final url, text). Raises FetchError."""
    opener = urllib.request.build_opener(_NoRedirect)
    current, _ = split_url(url)
    for _ in range(MAX_REDIRECTS + 1):
        current, host = split_url(current)
        if not allow_private:
            check_public_host(host)
        request = urllib.request.Request(current, headers={"User-Agent": USER_AGENT, "Accept": "text/html,*/*"})
        try:
            with opener.open(request, timeout=TIMEOUT) as resp:
                content_type = resp.headers.get_content_type()
                charset = resp.headers.get_content_charset() or "utf-8"
                if not content_type.startswith(_TEXT_TYPES):
                    raise FetchError(f"unsupported content type '{content_type}' (text pages only).")
                data = resp.read(MAX_BYTES + 1)
        except urllib.error.HTTPError as e:
            location = e.headers.get("Location") if e.code in (301, 302, 303, 307, 308) else None
            if location:
                current = urljoin(current, location)
                continue
            raise FetchError(f"HTTP {e.code} {e.reason} for {current}") from None
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise FetchError(f"request failed: {getattr(e, 'reason', e)}") from None
        try:
            text = data[:MAX_BYTES].decode(charset, errors="replace")
        except LookupError:
            text = data[:MAX_BYTES].decode("utf-8", errors="replace")
        if "html" in content_type:
            text = html_to_text(text)
        if len(data) > MAX_BYTES:
            text += "\n... (page truncated)"
        return current, text
    raise FetchError(f"too many redirects (more than {MAX_REDIRECTS}).")
