"""Tests for the static price table (#1416).

The load-bearing property is that an unknown target is unpriced, not free. A
silent 0.0 would make the cost objective blind while still looking healthy, so
these tests pin the three outcomes explicitly: priced, free, unpriced.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from proxy_app.telemetry.costs import DEFAULT_PRICES_PATH, Cost, PriceTable


@pytest.fixture()
def table() -> PriceTable:
    return PriceTable.from_mapping(
        {
            "provider_defaults": {"freeprov": {"input_per_mtok": 0.0, "output_per_mtok": 0.0}},
            "prices": {
                "paid/model-a": {"input_per_mtok": 0.59, "output_per_mtok": 0.79},
                "zero/model-b": {"input_per_mtok": 0, "output_per_mtok": 0},
            },
        }
    )


def test_cost_is_projected_from_tokens(table: PriceTable) -> None:
    cost = table.estimate(1_000_000, 1_000_000, "paid/model-a")

    assert cost.priced is True
    assert cost.usd == pytest.approx(1.38)
    assert cost.free is False


def test_token_counts_scale_linearly(table: PriceTable) -> None:
    cost = table.estimate(2_000, 500, "paid/model-a")

    # 2k prompt at 0.59/Mtok + 500 output at 0.79/Mtok
    assert cost.usd == pytest.approx(0.00118 + 0.000395)


def test_provider_default_marks_free_tier_free(table: PriceTable) -> None:
    cost = table.estimate(10_000, 10_000, "freeprov/any-model-at-all")

    assert cost.usd == 0.0
    assert cost.priced is True
    assert cost.free is True


def test_explicit_zero_price_is_free_not_unpriced(table: PriceTable) -> None:
    cost = table.estimate(1_000, 1_000, "zero/model-b")

    assert cost.free is True
    assert cost.priced is True


def test_unknown_target_is_unpriced_never_zero(table: PriceTable) -> None:
    cost = table.estimate(1_000, 1_000, "nowhere/unheard-of")

    assert cost.usd is None
    assert cost.priced is False
    assert cost.free is False


def test_unpriced_lookups_are_counted(table: PriceTable) -> None:
    table.estimate(1, 1, "paid/model-a")
    table.estimate(1, 1, "nowhere/unknown")

    stats = table.stats()

    assert stats["lookups"] == 2
    assert stats["unpriced"] == 1
    assert stats["unpriced_rate"] == pytest.approx(0.5)


def test_missing_table_prices_nothing(tmp_path: Path) -> None:
    empty = PriceTable.load(tmp_path / "absent.yaml")

    cost = empty.estimate(1_000, 1_000, "paid/model-a")

    assert cost.priced is False
    assert empty.stats()["unpriced_rate"] == 1.0


def test_targets_are_case_and_whitespace_insensitive(table: PriceTable) -> None:
    cost = table.estimate(1_000_000, 0, "  Paid/Model-A ")

    assert cost.usd == pytest.approx(0.59)


def test_bare_model_key_is_a_fallback(table: PriceTable) -> None:
    bare = PriceTable.from_mapping({"prices": {"model-c": {"input_per_mtok": 1.0, "output_per_mtok": 2.0}}})

    cost = bare.estimate(1_000_000, 1_000_000, "someprovider/model-c")

    assert cost.usd == pytest.approx(3.0)


def test_empty_entries_are_ignored_not_treated_as_free() -> None:
    table = PriceTable.from_mapping({"prices": {"broken/model": {"input_per_mtok": None}}})

    assert table.estimate(1, 1, "broken/model").priced is False


def test_repo_price_file_loads_and_prices_a_listed_model() -> None:
    table = PriceTable.load(DEFAULT_PRICES_PATH)

    cost = table.estimate(1_000_000, 0, "groq/llama-3.3-70b")

    assert cost.usd == pytest.approx(0.59)


def test_repo_price_file_leaves_unknown_providers_unpriced() -> None:
    table = PriceTable.load(DEFAULT_PRICES_PATH)

    assert table.estimate(1, 1, "not-a-provider/not-a-model").priced is False


def test_a_new_price_needs_no_code_change(tmp_path: Path) -> None:
    path = tmp_path / "prices.yaml"
    path.write_text(
        "prices:\n  newv/endor:\n    input_per_mtok: 2.0\n    output_per_mtok: 4.0\n"
    )

    table = PriceTable.load(path)

    assert table.estimate(1_000_000, 0, "newv/endor").usd == pytest.approx(2.0)


def test_cost_free_property_requires_priced() -> None:
    assert Cost(usd=None, priced=False).free is False
    assert Cost(usd=0.0, priced=True).free is True
    assert Cost(usd=0.01, priced=True).free is False


FREE_TIER_PROVIDERS = [
    "nvidia",
    "blaze-free",
    "cliproxyapi",
    "aihubmix",
    "g4f_gemini",
    "g4f_groq",
    "g4f_nvidia",
    "kilo",
    "kilocode",
    "gemini",
    "antigravity",
    "mistral",
    "freetheai",
    "futureppo",
    "pooled",
    "iamhc",
]


@pytest.mark.parametrize("provider", FREE_TIER_PROVIDERS)
def test_free_tier_providers_are_priced_at_zero(provider: str) -> None:
    """Every provider the provider DB classifies free must resolve to $0.

    Before this block existed, 122 of 133 routing targets were unpriced, so the
    cost ceiling in scripts/meta_loop.py could not reject anything.
    """
    table = PriceTable.load(DEFAULT_PRICES_PATH)

    cost = table.estimate(1_000_000, 1_000_000, f"{provider}/whatever-model")

    assert cost.priced is True
    assert cost.usd == 0.0
    assert cost.free is True


@pytest.mark.parametrize("provider", ["supacoder", "privaite", "tokenrouter"])
def test_paid_providers_stay_unpriced(provider: str) -> None:
    """Paid in the provider DB: no price means unpriced, never a silent zero."""
    table = PriceTable.load(DEFAULT_PRICES_PATH)

    assert table.estimate(1, 1, f"{provider}/whatever-model").priced is False
