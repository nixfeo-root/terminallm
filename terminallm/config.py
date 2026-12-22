"""Configuration: a small JSON file under ~/.terminallm.

AWS credentials are never read, written or stored here. TerminaLLM relies on
the standard AWS credential chain (environment, SSO, profiles, roles).
"""

from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULT_MODEL = "us.amazon.ergo-1.0"
DEFAULT_REGION = "us-east-1"

DEFAULT_CONFIG: dict = {
    "model_id": DEFAULT_MODEL,
    "region": DEFAULT_REGION,
    "profile": None,          # AWS profile name; None = default credential chain
    "max_tokens": 4096,
    "max_turns": 50,          # model calls allowed per user message
    "shell_timeout": 120,     # seconds
    "compact_threshold": 100_000,  # context tokens that trigger auto-compaction; 0 = never
    "prompt_caching": False,  # explicit cache points; only for models that support them
    "tools_enabled": True,
    "memory_enabled": True,
    "streaming": True,
    "current_skill": None,
    # Your prices, to see costs: model ID -> US dollars per million tokens,
    # {"input": ..., "output": ..., "cache_read": ..., "cache_write": ...}
    "prices": {},
}


def config_dir() -> Path:
    override = os.environ.get("TERMINALLM_HOME")
    return Path(override).expanduser() if override else Path.home() / ".terminallm"


def config_file() -> Path:
    return config_dir() / "config.json"


def memory_dir() -> Path:
    return config_dir() / "memory"


def ensure_dirs() -> None:
    memory_dir().mkdir(parents=True, exist_ok=True)


def load_config() -> dict:
    cfg = dict(DEFAULT_CONFIG)
    path = config_file()
    if path.exists():
        try:
            stored = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(stored, dict):
                cfg.update({k: v for k, v in stored.items() if k in DEFAULT_CONFIG})
        except (ValueError, OSError, RecursionError):
            pass  # not JSON, or not even text: fall back to defaults
    return cfg


def save_config(cfg: dict) -> None:
    ensure_dirs()
    data = {k: cfg.get(k, default) for k, default in DEFAULT_CONFIG.items()}
    write_json_atomic(config_file(), data)


def write_json_atomic(path: Path, data) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
    os.replace(tmp, path)
