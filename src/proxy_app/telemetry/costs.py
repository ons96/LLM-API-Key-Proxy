"""Static price table -> ``cost_usd`` from token counts (#1416).

Deliberately offline and stdlib-plus-yaml: the nightly meta-loop and the
offline replay both need to price a route without the network and without the
async ``ModelRegistry`` catalog.

The one rule that matters: a target missing from the table is **unpriced**,
which is ``cost is None`` and a counted lookup. It is never ``0.0``. Treating
unknown as free is how a cost objective goes quietly blind, so every estimate
carries ``priced`` and the table reports an unpriced rate.

``config/model_prices.yaml`` is the only thing that needs editing to add a
price; nothing here hardcodes a model name.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Tuple

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_PRICES_PATH = REPO_ROOT / "config" / "model_prices.yaml"

Rates = Tuple[float, float]


@dataclass(frozen=True)
class Cost:
    """A priced result. ``usd`` is None exactly when the target is unpriced."""

    usd: Optional[float]
    priced: bool

    @property
    def free(self) -> bool:
        """True only for a target priced at exactly zero."""
        return self.priced and self.usd == 0.0

    def as_dict(self) -> Dict[str, Any]:
        return {"cost_usd": self.usd, "priced": self.priced, "free": self.free}


def _normalise(target: str) -> str:
    return target.strip().lower()


def _as_rate(value: Any) -> Optional[float]:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _parse_entry(raw: Any) -> Optional[Rates]:
    """Accept ``input_per_mtok``/``output_per_mtok`` or the short aliases."""
    if not isinstance(raw, Mapping):
        return None
    input_rate = None
    output_rate = None
    for key in ("input_per_mtok", "input", "prompt"):
        if key in raw:
            input_rate = _as_rate(raw[key])
            break
    for key in ("output_per_mtok", "output", "completion"):
        if key in raw:
            output_rate = _as_rate(raw[key])
            break
    if input_rate is None or output_rate is None:
        return None
    return (input_rate, output_rate)


class PriceTable:
    """Immutable price lookup plus unpriced accounting."""

    def __init__(
        self,
        prices: Mapping[str, Rates],
        provider_defaults: Optional[Mapping[str, Rates]] = None,
    ) -> None:
        self._prices = {_normalise(key): value for key, value in prices.items()}
        self._provider_defaults = {
            _normalise(key): value for key, value in (provider_defaults or {}).items()
        }
        self._lookups = 0
        self._unpriced = 0

    # ---------- loading ----------

    @classmethod
    def from_mapping(cls, data: Mapping[str, Any]) -> "PriceTable":
        """Build a table from already-parsed YAML.

        A table with no ``prices`` key is read as a bare target -> rate mapping,
        which keeps small fixtures readable.
        """
        if not isinstance(data, Mapping):
            raise ValueError("price table must be a mapping")
        raw_prices = data.get("prices", data)
        if not isinstance(raw_prices, Mapping):
            raise ValueError("price table has no prices mapping")

        prices: Dict[str, Rates] = {}
        for target, raw in raw_prices.items():
            parsed = _parse_entry(raw)
            if parsed is not None:
                prices[str(target)] = parsed

        provider_defaults: Dict[str, Rates] = {}
        raw_defaults = data.get("provider_defaults")
        if isinstance(raw_defaults, Mapping):
            for provider, raw in raw_defaults.items():
                parsed = _parse_entry(raw)
                if parsed is not None:
                    provider_defaults[str(provider)] = parsed

        return cls(prices, provider_defaults)

    @classmethod
    def load(cls, path: Optional[Path] = None) -> "PriceTable":
        """Load the table. A missing file yields an empty table, not a crash.

        An empty table prices nothing, so every estimate is unpriced and the
        report says so -- the loop should notice a missing table, not inherit a
        silent zero.
        """
        table_path = Path(path) if path is not None else DEFAULT_PRICES_PATH
        if not table_path.exists():
            return cls({})
        with table_path.open() as handle:
            data = yaml.safe_load(handle)
        if data is None:
            return cls({})
        return cls.from_mapping(data)

    # ---------- lookup ----------

    def rates(self, target: str) -> Optional[Rates]:
        """Exact target, then the provider's default. None means unpriced."""
        key = _normalise(target)
        if key in self._prices:
            return self._prices[key]
        provider = key.split("/", 1)[0]
        if provider in self._provider_defaults:
            return self._provider_defaults[provider]
        if "/" in key:
            bare = key.split("/", 1)[1]
            if bare in self._prices:
                return self._prices[bare]
        return None

    def estimate(
        self,
        prompt_tokens: int,
        completion_tokens: int,
        target: str,
    ) -> Cost:
        """Cost in USD for a request. Counts the lookup for ``stats``."""
        self._lookups += 1
        rates = self.rates(target)
        if rates is None:
            self._unpriced += 1
            return Cost(usd=None, priced=False)
        input_rate, output_rate = rates
        usd = (
            max(prompt_tokens, 0) / 1_000_000 * input_rate
            + max(completion_tokens, 0) / 1_000_000 * output_rate
        )
        return Cost(usd=round(usd, 10), priced=True)

    # ---------- reporting ----------

    def stats(self) -> Dict[str, Any]:
        return {
            "lookups": self._lookups,
            "unpriced": self._unpriced,
            "unpriced_rate": (self._unpriced / self._lookups) if self._lookups else 0.0,
            "priced_targets": len(self._prices),
            "provider_defaults": len(self._provider_defaults),
        }
