"""Cost estimates from the prices the user wrote in their settings.

TerminaLLM carries no price list: Bedrock prices change and differ by region.
The settings file holds, per model ID, US dollars per million tokens:

    "prices": {"us.amazon.ergo-1.0": {"input": 3.0, "output": 15.0,
                                      "cache_read": 0.3, "cache_write": 3.75}}

"input" and "output" are required. Without "cache_read" or "cache_write", cached
tokens are counted at the input price, which can only overestimate.
"""

from __future__ import annotations

from typing import Any, Optional

REQUIRED = ("input", "output")
OPTIONAL = ("cache_read", "cache_write")
_USAGE_TO_PRICE = (
    ("inputTokens", "input"),
    ("outputTokens", "output"),
    ("cacheReadInputTokens", "cache_read"),
    ("cacheWriteInputTokens", "cache_write"),
)


def parse_prices(raw: Any) -> tuple[dict[str, dict[str, float]], list[str]]:
    """Returns (usable prices, problems). An entry with a problem is left out entirely:
    a wrong price must never produce a cost."""
    if raw in (None, {}):
        return {}, []
    if not isinstance(raw, dict):
        return {}, ['"prices" must be an object: model ID -> {"input": ..., "output": ...}']
    prices: dict[str, dict[str, float]] = {}
    problems: list[str] = []
    for model, entry in raw.items():
        if not isinstance(entry, dict):
            problems.append(f'prices for "{model}": must be an object with "input" and "output"')
            continue
        unknown = sorted(k for k in entry if k not in REQUIRED + OPTIONAL)
        missing = [k for k in REQUIRED if k not in entry]
        bad = [
            k for k, v in entry.items()
            if k not in unknown and (isinstance(v, bool) or not isinstance(v, (int, float)) or v < 0)
        ]
        if unknown:
            problems.append(f'prices for "{model}": unknown key {", ".join(unknown)}')
        elif missing:
            problems.append(f'prices for "{model}": "{missing[0]}" is missing')
        elif bad:
            problems.append(f'prices for "{model}": "{bad[0]}" must be a number, zero or more')
        else:
            prices[str(model)] = {k: float(v) for k, v in entry.items()}
    return prices, problems


def cost(usage: dict, price: dict[str, float]) -> float:
    """US dollars for one usage record, with prices per million tokens."""
    total = 0.0
    for usage_key, price_key in _USAGE_TO_PRICE:
        rate = price.get(price_key, price["input"])
        total += int(usage.get(usage_key, 0) or 0) * rate
    return total / 1_000_000


def session_cost(
    usage_by_model: dict[str, dict], prices: dict[str, dict[str, float]]
) -> tuple[Optional[float], list[str]]:
    """Returns (cost of the models that have a price, or None when none has; models
    that were used but have no price)."""
    total: Optional[float] = None
    unpriced: list[str] = []
    for model, usage in usage_by_model.items():
        if not any(usage.values()):
            continue
        if model in prices:
            total = (total or 0.0) + cost(usage, prices[model])
        else:
            unpriced.append(model)
    return total, sorted(unpriced)


def format_cost(amount: float) -> str:
    if amount == 0:
        return "$0.00"
    return f"${amount:.4f}" if amount < 0.01 else f"${amount:.2f}"
