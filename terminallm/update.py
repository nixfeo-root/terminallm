"""`terminallm update`: say whether PyPI has a newer version, and how to get it.

Nothing is installed, and nothing is asked at start-up: pypi.org gets one
request, when the user types the command. The request carries nothing about
the user or the project. Whatever goes wrong ends as one line for the user,
never as a traceback.
"""

from __future__ import annotations

import http.client
import json
import os
import socket
import ssl
import sys
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from importlib import metadata
from pathlib import Path
from typing import Callable, Optional

from . import __version__

PACKAGE = "terminallm"
PYPI_URL = f"https://pypi.org/pypi/{PACKAGE}/json"
TIMEOUT = 5  # seconds, for each step of the request
MAX_BYTES = 5_000_000  # the record is about 40 KB: anything far larger is not it
MAX_VERSION_LENGTH = 64
# What urllib and http.client say about a proxy setting they cannot read quotes the
# setting, which may hold a password: their own words are never repeated.
PROXY_SETTING = "the request could not be prepared (check the proxy settings of this machine)"

# The marker each way of installing a command leaves at the root of its environment, and its own way to update.
INSTALLERS = {
    "uv": ("uv-receipt.toml", f"uv tool upgrade {PACKAGE}"),
    "pipx": ("pipx_metadata.json", f"pipx upgrade {PACKAGE}"),
}
# Without a marker, the copy sits in an environment the user made: the command is the one of the
# tool that put it there. An environment made by uv has no pip.
IN_AN_ENVIRONMENT = {
    "uv pip": f"uv pip install --upgrade {PACKAGE}",
    "pip": f"python -m pip install --upgrade {PACKAGE}",
}
# A copy that does not come from PyPI and sits in a tool of uv: only its user can name again
# what it was installed from.
FROM_ELSEWHERE = "<what this copy was installed from>"


class UpdateError(Exception):
    """Why the latest version could not be found, in words for the user."""


@dataclass
class Report:
    current: str
    latest: str
    state: str  # "same", "newer" (PyPI has a newer one), "ahead", or "unknown" (the two cannot be ordered)
    installer: str  # "uv", "pipx", "uv pip", "pip", or "source" for a copy that does not come from PyPI
    origin: str = ""  # for "source": the folder or the address this copy comes from

    @property
    def command(self) -> str:
        """What to type to update; nothing for a copy that does not come from PyPI."""
        if self.installer == "source":
            return ""
        if self.installer in INSTALLERS:
            return INSTALLERS[self.installer][1]
        return IN_AN_ENVIRONMENT.get(self.installer, IN_AN_ENVIRONMENT["pip"])

    @property
    def in_an_environment(self) -> bool:
        """True when the command has to be typed in the environment that holds this copy."""
        return self.installer != "source" and self.installer not in INSTALLERS


def check(fetch: Optional[Callable[[], bytes]] = None) -> Report:
    """Ask PyPI once and compare. Raises UpdateError when PyPI cannot be asked."""
    latest = latest_version(fetch)
    installer, origin = this_install()
    return Report(__version__, latest, compare(__version__, latest), installer, origin)


# ── What PyPI has ────────────────────────────────────────────────────────────

def fetch_pypi(opener: Callable = urllib.request.urlopen) -> bytes:
    """The public record of the package on pypi.org."""
    request = urllib.request.Request(
        PYPI_URL, headers={"Accept": "application/json", "User-Agent": f"{PACKAGE}-update-check"}
    )
    try:
        return _read(opener, request, None)
    except urllib.error.URLError as e:
        second = _second_context() if isinstance(e.reason, ssl.SSLCertVerificationError) else None
        if second is None:
            raise
    # This Python does not find the certificates of the system: the request is
    # made once more with the ones the calls to AWS use. Still verified.
    return _read(opener, request, second)


def _read(opener: Callable, request: urllib.request.Request, context: Optional[ssl.SSLContext]) -> bytes:
    with opener(request, timeout=TIMEOUT, context=context) as response:
        return response.read(MAX_BYTES + 1)


def _second_context() -> Optional[ssl.SSLContext]:
    """A context that verifies with the certificate file the calls to AWS use:
    AWS_CA_BUNDLE when it is set, the file of botocore otherwise. None when
    there is no such file or it cannot be loaded."""
    try:
        from botocore.httpsession import where

        for path in (os.environ.get("AWS_CA_BUNDLE"), where()):
            if path and os.path.isfile(path):
                return ssl.create_default_context(cafile=path)
    except Exception:  # noqa: BLE001 - an internal of botocore, or a file that is not certificates: no second try
        pass
    return None


def latest_version(fetch: Optional[Callable[[], bytes]] = None) -> str:
    """The latest version on PyPI. Raises UpdateError with a reason in plain words."""
    try:
        raw = (fetch or fetch_pypi)()
    except urllib.error.HTTPError as e:
        raise UpdateError(f"pypi.org answered with an error ({e.code} {e.reason})") from None
    except urllib.error.URLError as e:
        if isinstance(e.reason, BaseException):
            raise UpdateError(_in_plain_words(e.reason)) from None
        raise UpdateError(str(e.reason or "").rstrip(".") or "the request failed") from None
    except OSError as e:
        raise UpdateError(_in_plain_words(e)) from None
    except (ValueError, http.client.InvalidURL):
        raise UpdateError(PROXY_SETTING) from None
    except Exception as e:  # noqa: BLE001 - whatever else: one line for the user, without the words of the error
        raise UpdateError(f"the request failed ({type(e).__name__})") from None
    unreadable = UpdateError("pypi.org sent an answer that could not be read")
    if len(raw) > MAX_BYTES:
        raise unreadable
    try:
        version = json.loads(raw)["info"]["version"]
    except (ValueError, KeyError, TypeError, RecursionError):
        raise unreadable from None
    if not isinstance(version, str) or not version.strip() or len(version) > MAX_VERSION_LENGTH:
        raise unreadable
    return version.strip()


def _in_plain_words(error: BaseException) -> str:
    if isinstance(error, ssl.SSLCertVerificationError):
        return "the certificate of pypi.org could not be verified"
    if isinstance(error, TimeoutError):
        return "no answer came in time"
    if isinstance(error, socket.gaierror):  # the name of pypi.org, or of a proxy set for this machine
        return "pypi.org could not be reached (no connection, or a name could not be resolved)"
    if isinstance(error, OSError) and error.strerror:  # "Connection refused", without its error number
        return error.strerror[:1].lower() + error.strerror[1:].rstrip(".")
    return str(error).rstrip(".") or type(error).__name__


def compare(current: str, latest: str) -> str:
    """"same", "newer" when `latest` is the newer one, "ahead" when `current` is,
    "unknown" when one of them is not plain numbers and dots."""
    if current.strip() == latest.strip():
        return "same"
    mine, theirs = _numbers(current), _numbers(latest)
    if mine is None or theirs is None:
        return "unknown"
    width = max(len(mine), len(theirs))
    mine += (0,) * (width - len(mine))
    theirs += (0,) * (width - len(theirs))
    if mine == theirs:
        return "same"
    return "newer" if theirs > mine else "ahead"


def _numbers(version: str) -> Optional[tuple[int, ...]]:
    parts = version.strip().split(".")
    if not all(part.isascii() and part.isdigit() and len(part) <= 18 for part in parts):
        return None
    return tuple(int(part) for part in parts)


# ── How this copy was installed ──────────────────────────────────────────────

def how_to_add(requirement: str) -> tuple[str, bool]:
    """What to type to add `requirement`, a package with one of its extras ("botocore[crt]"),
    next to the copy that is running, and whether it has to be typed in the environment that
    holds this copy (a copy installed as a command has a command that works from anywhere).
    Nothing is installed here either."""
    holder = this_environment()
    if holder == "pipx":
        # Not `pipx inject`: it leaves alone a package that is there already, as botocore is,
        # and with --force takes it again from the index, at a version the rest of the copy may
        # refuse (it then puts everything back and adds nothing). The installer run inside the
        # copy keeps the package as it is and adds what its extra asks for, at the version that
        # package wants, also over an older one.
        return f'pipx runpip {PACKAGE} install "{requirement}"', False
    if holder == "uv":
        name = FROM_ELSEWHERE if this_install()[0] == "source" else PACKAGE
        return f'uv tool install {name} --with "{requirement}"', False
    if holder == "uv pip":
        return f'uv pip install "{requirement}"', True
    return f'python -m pip install "{requirement}"', True


def this_environment() -> str:
    """Which tool holds the environment the running copy sits in, wherever the copy itself
    comes from: see who_holds. It never raises."""
    try:
        try:
            installer = (metadata.distribution(PACKAGE).read_text("INSTALLER") or "").strip()
        except metadata.PackageNotFoundError:
            installer = ""
        return who_holds(Path(sys.prefix), installer)
    except Exception:  # noqa: BLE001 - as for this_install: the general answer
        return "pip"


def who_holds(prefix: Path, installer: str = "") -> str:
    """"uv" or "pipx" for the environment of a command they installed, which keeps their marker
    at its root `prefix`; "uv pip" or "pip" for any other, after the name the installer wrote
    about itself."""
    for name, (marker, _) in INSTALLERS.items():
        if (prefix / marker).is_file():
            return name
    return "uv pip" if installer == "uv" else "pip"


def this_install() -> tuple[str, str]:
    """How the copy that is running was installed: see how_installed. It never
    raises: when nothing can be told, the answer is the general one."""
    try:
        try:
            distribution = metadata.distribution(PACKAGE)
            direct_url = distribution.read_text("direct_url.json")
            installer = distribution.read_text("INSTALLER")
        except metadata.PackageNotFoundError:
            direct_url = installer = None
        return how_installed(Path(sys.prefix), Path(__file__).resolve().parent, direct_url, (installer or "").strip())
    except Exception:  # noqa: BLE001 - telling how to update must not stop the answer about versions
        return "pip", ""


def how_installed(prefix: Path, package_dir: Path, direct_url: Optional[str], installer: str = "") -> tuple[str, str]:
    """("uv" | "pipx" | "uv pip" | "pip", "") for a copy that comes from an
    index such as PyPI; ("source", where from) for one that runs from a source
    folder or was installed from a folder, a file or an address.

    `prefix` is the root of the Python environment, `package_dir` the folder of
    this package, `direct_url` the content of the direct_url.json an installer
    writes for anything that does not come from an index (none otherwise), and
    `installer` the name the installer wrote about itself."""
    source = package_dir.parent
    # A source folder holds the project file and, unlike an environment where
    # some package left such a file, no metadata of an installed copy.
    if (source / "pyproject.toml").is_file() and not any(source.glob(f"{PACKAGE}-*.dist-info")):
        return "source", str(source)
    origin = _origin(direct_url)
    if origin:
        return "source", origin
    return who_holds(prefix, installer), ""


def _origin(direct_url: Optional[str]) -> str:
    """The folder or file a copy was installed from, or its address without any
    name or password written in it. Empty when it cannot be told."""
    try:
        parts = urllib.parse.urlsplit(json.loads(direct_url or "{}").get("url") or "")
        if parts.scheme == "file":
            # A folder on another machine keeps the name of that machine: //server/share/folder.
            server = parts.hostname if parts.hostname and parts.hostname != "localhost" else ""
            path = (f"//{server}" if server else "") + parts.path
            # Off Windows the conversion is only the decoding of %xx, and recent Pythons refuse "//" there.
            return urllib.request.url2pathname(path) if os.name == "nt" else urllib.parse.unquote(path)
        if not parts.hostname:
            return ""
        host = f"[{parts.hostname}]" if ":" in parts.hostname else parts.hostname
        host += f":{parts.port}" if parts.port else ""
        return urllib.parse.urlunsplit((parts.scheme, host, parts.path, "", ""))
    except (ValueError, AttributeError, TypeError, OSError):
        return ""
