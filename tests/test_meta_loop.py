"""Tests for the nightly meta-loop (scripts/meta_loop.py, #1419).

The workflow that runs this lands unattended on a cron, so the properties that
matter are the ones that decide whether it may touch ``config/`` at all:

- a proposal reorders chains by score and nothing else
- a second run on an unchanged scorecard proposes nothing (no churn commits)
- a chain without enough samples is left alone
- ``--inject-bad`` produces a config the verifier rejects, which is what
  exercises the draft-PR path
- ``guard`` reports every working-tree path outside the allowed prefixes
"""

from __future__ import annotations

import json
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))

import meta_loop  # noqa: E402
from proxy_app.telemetry.costs import PriceTable  # noqa: E402

CONFIG = """\
virtual_models:
  chat-fast:
    fallback_chain:
      - provider: slow
        model: big
        priority: 1
      - provider: fast
        model: small
        priority: 2
  title-fast:
    fallback_chain:
      - provider: only
        model: solo
        priority: 1
"""


def scorecard(scores: dict[str, float], samples: int = 10) -> dict:
    """Build the scorecard shape ``aggregate`` writes."""
    return {
        "min_samples": 5,
        "models": {
            key: {"samples": samples, "score": score, "avg_latency_ms": 100.0}
            for key, score in scores.items()
        },
    }


@pytest.fixture()
def config_file(tmp_path: Path) -> Path:
    path = tmp_path / "virtual_models.yaml"
    path.write_text(CONFIG)
    return path


def order(config_path: Path) -> list[str]:
    """Return ``provider/model`` in file order for the first chain."""
    providers = [
        line.split(":", 1)[1].strip()
        for line in config_path.read_text().splitlines()
        if line.strip().startswith("- provider:")
    ]
    models = [
        line.split(":", 1)[1].strip()
        for line in config_path.read_text().splitlines()
        if line.strip().startswith("model:")
    ]
    return [f"{provider}/{model}" for provider, model in zip(providers, models)]


def test_propose_reorders_chain_by_score(config_file: Path) -> None:
    report = meta_loop.propose(
        config_file,
        scorecard({"slow/big": 0.2, "fast/small": 0.9}),
    )

    assert report["changed"] is True
    assert report["reordered"] is True
    assert report["reordered_chains"] == ["chat-fast"]
    assert order(config_file)[:2] == ["fast/small", "slow/big"]


def test_propose_is_idempotent(config_file: Path) -> None:
    card = scorecard({"slow/big": 0.2, "fast/small": 0.9})

    assert meta_loop.propose(config_file, card)["changed"] is True
    text_after_first = config_file.read_text()

    second = meta_loop.propose(config_file, card)

    assert second["changed"] is False
    assert config_file.read_text() == text_after_first


def test_chain_below_min_samples_is_left_alone(config_file: Path) -> None:
    original = config_file.read_text()

    report = meta_loop.propose(
        config_file,
        scorecard({"slow/big": 0.1, "fast/small": 0.9}, samples=1),
    )

    assert report["changed"] is False
    assert config_file.read_text() == original


def test_proposal_keeps_priorities_contiguous(config_file: Path) -> None:
    meta_loop.propose(config_file, scorecard({"slow/big": 0.2, "fast/small": 0.9}))

    report = meta_loop.verify(config_file)

    assert report["ok"] is True, report["errors"]


def test_inject_bad_produces_a_config_verify_rejects(config_file: Path) -> None:
    meta_loop.propose(
        config_file,
        scorecard({"slow/big": 0.2, "fast/small": 0.9}),
        inject_bad=True,
    )

    report = meta_loop.verify(config_file)

    assert report["ok"] is False
    assert any("provider must be a non-empty string" in error for error in report["errors"])


def price_table() -> PriceTable:
    return PriceTable.from_mapping(
        {
            "provider_defaults": {"freeprov": {"input_per_mtok": 0.0, "output_per_mtok": 0.0}},
            "prices": {"paid/model-a": {"input_per_mtok": 0.59, "output_per_mtok": 0.79}},
        }
    )


def snapshot(tmp_path: Path) -> Path:
    payload = {
        "rows": [
            {
                "provider": "paid",
                "model": "model-a",
                "success": True,
                "response_time_ms": 100,
                "prompt_tokens": 1_000_000,
                "completion_tokens": 0,
            },
            {
                "provider": "freeprov",
                "model": "free-model",
                "success": True,
                "response_time_ms": 200,
                "prompt_tokens": 5_000,
                "completion_tokens": 5_000,
            },
            {
                "provider": "nowhere",
                "model": "unknown",
                "success": False,
                "response_time_ms": 300,
                "prompt_tokens": 10,
                "completion_tokens": 10,
            },
        ]
    }
    path = tmp_path / "snapshot.json"
    path.write_text(json.dumps(payload))
    return path


def test_scorecard_prices_known_models(tmp_path: Path) -> None:
    card = meta_loop.aggregate(snapshot(tmp_path), prices=price_table())

    entry = card["models"]["paid/model-a"]
    assert entry["cost_usd"] == pytest.approx(0.59)
    assert entry["priced"] is True
    assert entry["free"] is False


def test_scorecard_marks_free_tier_models_free(tmp_path: Path) -> None:
    card = meta_loop.aggregate(snapshot(tmp_path), prices=price_table())

    entry = card["models"]["freeprov/free-model"]
    assert entry["cost_usd"] == 0.0
    assert entry["free"] is True


def test_scorecard_counts_unpriced_models(tmp_path: Path) -> None:
    card = meta_loop.aggregate(snapshot(tmp_path), prices=price_table())

    entry = card["models"]["nowhere/unknown"]
    assert entry["cost_usd"] is None
    assert entry["priced"] is False
    assert card["unpriced_models"] == 1
    assert card["priced_models"] == 2
    assert card["unpriced_rate"] == pytest.approx(round(1 / 3, 6))
    assert card["cost_usd_total"] == pytest.approx(0.59)


def test_composite_is_unchanged_for_free_and_unpriced_models() -> None:
    base = meta_loop._composite(0.9, 500.0)

    assert meta_loop._composite(0.9, 500.0, 0.0) == base
    assert meta_loop._composite(0.9, 500.0, None) == base


def test_composite_halves_at_one_dollar_per_mtok() -> None:
    base = meta_loop._composite(1.0, 1000.0)

    assert meta_loop._composite(1.0, 1000.0, 1.0) == pytest.approx(base / 2, rel=1e-4)
    assert meta_loop._composite(1.0, 1000.0, 0.5) < meta_loop._composite(1.0, 1000.0, 0.1)


def test_free_model_outranks_an_identical_paid_model(tmp_path: Path) -> None:
    twins = {
        "rows": [
            {
                "provider": "paid",
                "model": "model-a",
                "success": True,
                "response_time_ms": 200,
                "prompt_tokens": 1_000,
                "completion_tokens": 0,
            },
            {
                "provider": "freeprov",
                "model": "free-model",
                "success": True,
                "response_time_ms": 200,
                "prompt_tokens": 1_000,
                "completion_tokens": 0,
            },
        ]
    }
    path = tmp_path / "twins.json"
    path.write_text(json.dumps(twins))

    card = meta_loop.aggregate(path, prices=price_table())

    paid = card["models"]["paid/model-a"]
    free = card["models"]["freeprov/free-model"]
    assert paid["usd_per_mtok"] == pytest.approx(0.59)
    assert free["usd_per_mtok"] is None
    assert free["score"] > paid["score"]


def test_priced_model_without_token_counts_is_not_penalised(tmp_path: Path) -> None:
    # No token columns means no unit price; guessing one would silently move a
    # chain on a snapshot that simply did not record usage.
    path = tmp_path / "no-tokens.json"
    path.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "provider": "paid",
                        "model": "model-a",
                        "success": True,
                        "response_time_ms": 200,
                    }
                ]
            }
        )
    )

    card = meta_loop.aggregate(path, prices=price_table())

    entry = card["models"]["paid/model-a"]
    assert entry["usd_per_mtok"] is None
    assert entry["score"] == meta_loop._composite(1.0, 200.0)


def test_scorecard_without_a_table_is_entirely_unpriced(tmp_path: Path) -> None:
    card = meta_loop.aggregate(snapshot(tmp_path), prices=None)
    # prices=None loads config/model_prices.yaml, which knows none of the
    # fixture's targets, so the rate must be 1.0 rather than a silent 0.0.
    assert card["unpriced_rate"] == pytest.approx(1.0)
    assert card["cost_usd_total"] == 0.0


def test_percentiles_are_observed_latencies(tmp_path: Path) -> None:
    values = (100, 200, 300, 400, 1000)
    path = tmp_path / "latency.json"
    path.write_text(
        json.dumps(
            {
                "rows": [
                    {
                        "provider": "p",
                        "model": "m",
                        "success": True,
                        "response_time_ms": value,
                    }
                    for value in values
                ]
            }
        )
    )

    entry = meta_loop.aggregate(path, prices=price_table())["models"]["p/m"]

    # Nearest-rank: p50 must be a latency a request actually had.
    assert entry["p50_latency_ms"] == 300.0
    assert entry["p95_latency_ms"] == 1000.0


def test_percentile_helper_handles_empty_and_single_samples() -> None:
    assert meta_loop._percentile([], 0.5) is None
    assert meta_loop._percentile([7.0], 0.95) == 7.0


def test_fallback_rate_counts_retried_requests(tmp_path: Path) -> None:
    rows = [
        {"provider": "p", "model": "m", "success": False, "response_time_ms": 10, "request_id": "r1"},
        {"provider": "p", "model": "m", "success": True, "response_time_ms": 20, "request_id": "r1"},
        {"provider": "p", "model": "m", "success": True, "response_time_ms": 30, "request_id": "r2"},
    ]
    path = tmp_path / "fallbacks.json"
    path.write_text(json.dumps({"rows": rows}))

    card = meta_loop.aggregate(path, prices=price_table())

    assert card["requests"] == 2
    assert card["fallback_requests"] == 1
    assert card["fallback_rate"] == pytest.approx(0.5)


def test_fallback_rate_is_null_without_request_ids(tmp_path: Path) -> None:
    card = meta_loop.aggregate(snapshot(tmp_path), prices=price_table())

    assert card["requests"] is None
    assert card["fallback_requests"] is None
    assert card["fallback_rate"] is None


def test_markdown_shows_cost_and_unpriced_state(tmp_path: Path) -> None:
    card = meta_loop.aggregate(snapshot(tmp_path), prices=price_table())

    markdown = meta_loop.render_scorecard_markdown(card)

    assert "cost_usd" in markdown
    assert "unpriced" in markdown
    assert "0.59" in markdown
    assert "null" in markdown
    assert "p50_latency_ms" in markdown
    assert "p95_latency_ms" in markdown
    assert "fallback_rate" in markdown


def test_sqlite_aggregate_prices_token_columns(tmp_path: Path) -> None:
    # Not "telemetry.db": the conftest autouse fixture reserves that name for the
    # telemetry singleton, and this test needs to own its own schema.
    db = tmp_path / "scorecard-source.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE llm_events (provider TEXT, model TEXT, success INTEGER,"
        " response_time_ms REAL, prompt_tokens INTEGER, completion_tokens INTEGER)"
    )
    conn.execute(
        "INSERT INTO llm_events VALUES ('paid', 'model-a', 1, 100, 1000000, 0)"
    )
    conn.commit()
    conn.close()

    card = meta_loop.aggregate(db, prices=price_table())

    assert card["models"]["paid/model-a"]["cost_usd"] == pytest.approx(0.59)


def test_live_schema_input_and_output_tokens_are_priced(tmp_path: Path) -> None:
    # The real api_calls schema names the columns input_tokens/output_tokens.
    # Reading only prompt_tokens/completion_tokens priced the live database at
    # zero and reported every model as free.
    db = tmp_path / "live-schema.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE api_calls (id INTEGER PRIMARY KEY, provider TEXT NOT NULL,"
        " model TEXT NOT NULL, success BOOLEAN, response_time_ms INTEGER,"
        " input_tokens INTEGER, output_tokens INTEGER, cost_estimate_usd REAL)"
    )
    conn.execute(
        "INSERT INTO api_calls (provider, model, success, response_time_ms,"
        " input_tokens, output_tokens, cost_estimate_usd)"
        " VALUES ('paid', 'model-a', 1, 100, 1000000, 0, 0.59)"
    )
    conn.commit()
    conn.close()

    card = meta_loop.aggregate(db, prices=price_table())

    entry = card["models"]["paid/model-a"]
    assert entry["prompt_tokens"] == 1_000_000
    assert entry["cost_usd"] == pytest.approx(0.59)
    assert entry["cost_source"] == "table"
    assert entry["usd_per_mtok"] == pytest.approx(0.59)


def test_recorded_cost_is_used_when_there_are_no_token_counts(tmp_path: Path) -> None:
    db = tmp_path / "recorded.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE api_calls (id INTEGER PRIMARY KEY, provider TEXT NOT NULL,"
        " model TEXT NOT NULL, success BOOLEAN, response_time_ms INTEGER,"
        " input_tokens INTEGER, output_tokens INTEGER, cost_estimate_usd REAL)"
    )
    conn.execute(
        "INSERT INTO api_calls (provider, model, success, response_time_ms,"
        " input_tokens, output_tokens, cost_estimate_usd)"
        " VALUES ('paid', 'model-a', 1, 200, NULL, NULL, 0.25)"
    )
    conn.commit()
    conn.close()

    card = meta_loop.aggregate(db, prices=price_table())

    entry = card["models"]["paid/model-a"]
    assert entry["cost_usd"] == pytest.approx(0.25)
    assert entry["cost_source"] == "recorded"
    assert entry["priced"] is True
    assert entry["free"] is False


def test_llm_events_cost_usd_is_read_as_recorded_spend(tmp_path: Path) -> None:
    db = tmp_path / "llm-events.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE llm_events (provider TEXT, model TEXT, status TEXT,"
        " total_ms REAL, prompt_tokens INTEGER, completion_tokens INTEGER,"
        " cost_usd REAL)"
    )
    conn.execute(
        "INSERT INTO llm_events VALUES ('paid', 'model-a', 'ok', 100, NULL, NULL, 0.25)"
    )
    conn.commit()
    conn.close()

    card = meta_loop.aggregate(db, prices=price_table())

    entry = card["models"]["paid/model-a"]
    assert entry["cost_usd"] == pytest.approx(0.25)
    assert entry["cost_source"] == "recorded"


def test_sqlite_prefers_the_table_that_has_provider_columns(tmp_path: Path) -> None:
    db = tmp_path / "both-tables.db"
    conn = sqlite3.connect(db)
    conn.execute("CREATE TABLE api_calls (id INTEGER, latency REAL)")
    conn.execute(
        "CREATE TABLE llm_events (provider TEXT, model TEXT, success INTEGER,"
        " response_time_ms REAL, prompt_tokens INTEGER, completion_tokens INTEGER)"
    )
    conn.execute(
        "INSERT INTO llm_events VALUES ('paid', 'model-a', 1, 100, 1000000, 0)"
    )
    conn.commit()
    conn.close()

    card = meta_loop.aggregate(db, prices=price_table())

    assert "paid/model-a" in card["models"]
    assert card["models"]["paid/model-a"]["cost_usd"] == pytest.approx(0.59)


def test_guard_reports_paths_outside_the_allowlist(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    (repo / "config").mkdir(parents=True)
    (repo / "scripts").mkdir()
    (repo / "config" / "virtual_models.yaml").write_text(CONFIG)
    (repo / "scripts" / "stowaway.py").write_text("")
    subprocess.run(["git", "init", "-q"], cwd=repo, check=True)

    assert meta_loop.guard(["config"], root=repo) == ["scripts/stowaway.py"]


# ------------------------------------------------------------ cost ceiling


def ceiling_config(tmp_path: Path, entries: list[tuple[str, str]]) -> Path:
    body = ["virtual_models:", "  chat-fast:", "    fallback_chain:"]
    for index, (provider, model) in enumerate(entries, start=1):
        body.extend(
            [
                f"      - provider: {provider}",
                f"        model: {model}",
                f"        priority: {index}",
            ]
        )
    path = tmp_path / "virtual_models.yaml"
    path.write_text("\n".join(body) + "\n")
    return path


def test_ceiling_rejects_a_candidate_above_the_cap(tmp_path: Path) -> None:
    config = ceiling_config(tmp_path, [("cheap", "free-model"), ("pricey", "opus")])
    card = {"models": {"pricey/opus": {"prompt_tokens": 100, "completion_tokens": 900}}}
    table = PriceTable.from_mapping(
        {
            "prices": {
                "cheap/free-model": {"input_per_mtok": 0.0, "output_per_mtok": 0.0},
                "pricey/opus": {"input_per_mtok": 5.0, "output_per_mtok": 5.0},
            }
        }
    )

    report = meta_loop.project_cost(config, card, table, ceiling_usd=0.5)

    assert report["ok"] is False
    assert report["over_ceiling"] == ["pricey/opus"]
    assert report["max_usd_per_mtok"] == pytest.approx(5.0)


def test_ceiling_accepts_a_free_candidate(tmp_path: Path) -> None:
    config = ceiling_config(tmp_path, [("cheap", "free-model")])
    table = PriceTable.from_mapping(
        {"prices": {"cheap/free-model": {"input_per_mtok": 0.0, "output_per_mtok": 0.0}}}
    )

    report = meta_loop.project_cost(config, {"models": {}}, table, ceiling_usd=0.5)

    assert report["ok"] is True
    assert report["max_usd_per_mtok"] == 0.0
    assert report["over_ceiling"] == []


def test_ceiling_never_reads_an_unpriced_target_as_free(tmp_path: Path) -> None:
    config = ceiling_config(tmp_path, [("mystery", "unlisted")])
    table = PriceTable.from_mapping({"prices": {}})

    report = meta_loop.project_cost(config, {"models": {}}, table, ceiling_usd=0.5)

    assert report["unpriced_targets"] == 1
    assert report["unpriced_rate"] == pytest.approx(1.0)
    assert report["max_usd_per_mtok"] is None
    assert report["targets"]["mystery/unlisted"]["priced"] is False


def test_ceiling_prices_the_token_mix_the_scorecard_observed(tmp_path: Path) -> None:
    """90% completion at 10/Mtok and 10% prompt at 2/Mtok blends to 9.2."""
    config = ceiling_config(tmp_path, [("paid", "model-a")])
    card = {"models": {"paid/model-a": {"prompt_tokens": 100, "completion_tokens": 900}}}
    table = PriceTable.from_mapping(
        {"prices": {"paid/model-a": {"input_per_mtok": 2.0, "output_per_mtok": 10.0}}}
    )

    report = meta_loop.project_cost(config, card, table, ceiling_usd=20.0)

    assert report["ok"] is True
    assert report["max_usd_per_mtok"] == pytest.approx(9.2)


def test_ceiling_without_a_cap_only_reports(tmp_path: Path) -> None:
    config = ceiling_config(tmp_path, [("pricey", "opus")])
    table = PriceTable.from_mapping(
        {"prices": {"pricey/opus": {"input_per_mtok": 50.0, "output_per_mtok": 50.0}}}
    )

    report = meta_loop.project_cost(config, {"models": {}}, table, ceiling_usd=None)

    assert report["ok"] is True
    assert report["over_ceiling"] == []


def test_ceiling_cli_exits_three_when_rejected(tmp_path: Path) -> None:
    config = ceiling_config(tmp_path, [("pricey", "opus")])
    card = tmp_path / "scorecard.json"
    card.write_text(json.dumps({"models": {}}))
    prices = tmp_path / "prices.yaml"
    prices.write_text(
        "prices:\n  pricey/opus:\n    input_per_mtok: 5.0\n    output_per_mtok: 5.0\n"
    )

    code = meta_loop.main(
        [
            "ceiling",
            "--config", str(config),
            "--scorecard", str(card),
            "--prices", str(prices),
            "--ceiling-usd", "0.5",
        ]
    )

    assert code == 3


def test_ceiling_defaults_to_the_loop_policy(tmp_path: Path) -> None:
    policy = tmp_path / "loop_policy.yaml"
    policy.write_text("cost_ceiling:\n  enabled: true\n  max_usd_per_mtok: 0.25\n")

    assert meta_loop._policy_ceiling(policy) == pytest.approx(0.25)


def test_ceiling_disabled_in_the_policy_means_no_cap(tmp_path: Path) -> None:
    policy = tmp_path / "loop_policy.yaml"
    policy.write_text("cost_ceiling:\n  enabled: false\n  max_usd_per_mtok: 0.25\n")

    assert meta_loop._policy_ceiling(policy) is None


def test_ceiling_falls_back_when_the_policy_is_unusable(tmp_path: Path) -> None:
    policy = tmp_path / "loop_policy.yaml"
    policy.write_text("cost_ceiling: [not, a, mapping]\n")

    assert meta_loop._policy_ceiling(policy) == meta_loop.DEFAULT_COST_CEILING_USD


def test_routing_targets_are_mostly_priced() -> None:
    """Ratchet: the ceiling is only a gate if it can see most of the config.

    Was 122 of 133 targets unpriced (unpriced_rate 1.0) before the free-tier
    provider defaults were added. Deliberately paid/unclassified providers stay
    unpriced, so this can never reach 0.
    """
    report = meta_loop.project_cost(
        meta_loop.DEFAULT_CONFIG,
        {"models": {}},
        table=meta_loop._price_table(),
        ceiling_usd=meta_loop._policy_ceiling(),
    )

    assert report["unpriced_rate"] <= 0.2
    assert report["ok"] is True
