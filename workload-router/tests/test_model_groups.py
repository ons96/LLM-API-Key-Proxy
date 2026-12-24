"""Alias groups, gateway ranking ingest and snapshots (provider-free)."""

from pathlib import Path

import pytest

from model_groups import (ALIAS_GROUPS, AliasGroup, alias_group, intelligence_index,
                          load_rankings, load_snapshot, merge_rankings,
                          parse_rankings_yaml, resolve_score, write_snapshot)
from newapi_runtime import LEGACY_ALIASES, MODEL_ALIASES, prepare

CONFIG = Path(__file__).resolve().parents[2] / "config"
SNAPSHOT = Path(__file__).resolve().parents[1] / "config" / "model_intelligence.json"


def body(model: str, **options) -> dict:
    return {"model": model, "messages": [{"role": "user", "content": "hi"}], **options}


def test_alias_groups_cover_every_alias_and_keep_legacy_profiles():
    assert set(ALIAS_GROUPS) == set(MODEL_ALIASES)
    for name, (profile, step) in LEGACY_ALIASES.items():
        group = ALIAS_GROUPS[name]
        assert (group.profile, group.step) == (profile, step)
    for name in ("auto", "auto-chat", "auto-code", "auto-coding"):
        assert ALIAS_GROUPS[name].intelligence_floor == 0.0
        assert ALIAS_GROUPS[name].tier == ""


def test_gateway_tier_floors_and_exponents_are_preserved():
    elite = alias_group("coding-elite")
    assert (elite.tier, elite.intelligence_floor, elite.intelligence_weight) == ("elite", 0.55, 3)
    fast = alias_group("coding-fast")
    assert (fast.tier, fast.intelligence_floor, fast.intelligence_weight) == ("fast", 0.20, 1)
    assert alias_group("agent-explore").intelligence_floor == 0.20
    assert alias_group("agent-librarian").intelligence_floor == 0.35
    assert alias_group("agent-build").intelligence_floor == 0.45
    assert alias_group("agent-oracle").intelligence_floor == 0.55
    assert alias_group("agent-momus").intelligence_floor == 0.40
    assert alias_group("glm5-elite").intelligence_floor == 0.40
    # Gateway default tier for aliases without an explicit entry.
    assert alias_group("coding-free").intelligence_floor == 0.30
    assert alias_group("coding-free").intelligence_weight == 2
    assert alias_group("chat-rp").intelligence_floor == 0.10
    with pytest.raises(ValueError):
        alias_group("unknown-model")


def test_prepare_carries_alias_tier_into_work():
    prepared = prepare(body("coding-elite"))
    assert prepared.work.profile == "auto-coding"
    assert prepared.work.step == "implement"
    assert prepared.work.tier == "elite"
    assert prepared.work.min_intelligence == 0.55
    assert prepared.work.intelligence_weight == 3
    # Explicit step override still keeps the alias's tier request.
    override = prepare(body("coding-elite"), step="debug")
    assert override.work.step == "debug"
    assert override.work.min_intelligence == 0.55
    # Public profiles and classified `auto` stay any-tier.
    assert prepare(body("auto-coding")).work.min_intelligence == 0.0
    auto = prepare({"model": "auto", "messages": [{"role": "user", "content": "implement this"}]})
    assert auto.work.profile == "auto-coding" and auto.work.min_intelligence == 0.0


def test_rankings_parser_reads_coding_and_chat_formats():
    text = """
metadata:
  source: test
models:
- id: google/gemini-3-flash
  name: Gemini
  scores:
    composite_score: 78.0
  best_for:
    - coding-smart
- id: "openai/gpt-5-2"
  scores:
    composite_score: -1
- id: qwen/qwen3-coder-next (qwen)
  scores:
    composite_score: 62.87
"""
    parsing = parse_rankings_yaml(text)
    assert parsing["google/gemini-3-flash"] == pytest.approx(0.78)
    assert "openai/gpt-5-2" not in parsing
    assert parsing["qwen/qwen3-coder-next (qwen)"] == pytest.approx(0.6287)

    chat = parse_rankings_yaml("""
models:
  - id: "google/gemini-3-pro"
    intelligence_score: 94.5
    response_time_seconds: 8.2
  - id: failing
    intelligence_score: -1
""")
    assert chat == {"google/gemini-3-pro": pytest.approx(0.945)}


def test_duplicate_ids_keep_the_higher_score_and_chat_index_wins_merge():
    coding = parse_rankings_yaml("""
models:
- id: qwen3-coder-next
  scores:
    composite_score: 38.0
""")
    assert coding["qwen3-coder-next"] == pytest.approx(0.38)
    merged = merge_rankings({"m": 0.4, "x": 0.5}, {"m": 0.9})
    assert merged == {"m": 0.9, "x": 0.5}
    with pytest.raises(ValueError):
        merge_rankings({"m": 1.5})


def test_resolution_matches_provider_suffix_and_parentheses():
    index = intelligence_index({
        "qwen/qwen3-coder-next (qwen)": 0.6287,
        "thinker": 0.5,
        "google/gemini-3-pro": 0.945,
    })
    assert resolve_score("qwen3-coder-next:free", index) == pytest.approx(0.6287)
    assert resolve_score("google/gemini-3-pro", index) == pytest.approx(0.945)
    assert resolve_score("other/thinker:free", index) == pytest.approx(0.5)
    assert resolve_score("unranked-model", index) is None


def test_snapshot_roundtrip_and_committed_snapshot_loads(tmp_path):
    target = tmp_path / "intelligence.json"
    write_snapshot(target, {"qwen/qwen3-coder-next": 0.6287, "google/gemini-3-pro": 0.945},
                   ["test"], generated="2026-12-23T00:00:00Z")
    assert load_snapshot(target) == {"qwen/qwen3-coder-next": 0.6287,
                                     "google/gemini-3-pro": 0.945}
    committed = load_snapshot(SNAPSHOT)
    assert len(committed) >= 200
    assert committed["google/gemini-3-pro"] == pytest.approx(0.945)
    bad = tmp_path / "bad.json"
    bad.write_text('{"version": 1, "models": {"m": 1.5}}')
    with pytest.raises(ValueError):
        load_snapshot(bad)
    bad.write_text('{"models": {}}')
    with pytest.raises(ValueError):
        load_snapshot(bad)


def test_repository_rankings_parse_when_present():
    if not (CONFIG / "model_rankings.yaml").is_file():
        pytest.skip("gateway config not present in this checkout")
    coding = load_rankings(CONFIG / "model_rankings.yaml")
    chat = load_rankings(CONFIG / "chat_model_rankings.yaml")
    assert len(coding) >= 200 and len(chat) >= 10
    assert coding["google/gemini-3-flash"] == pytest.approx(0.78)
    assert chat["google/gemini-3-pro"] == pytest.approx(0.945)


def test_alias_group_validation_rejects_bad_values():
    with pytest.raises(ValueError):
        AliasGroup("unknown", "chat")
    with pytest.raises(ValueError):
        AliasGroup("auto-chat", "chat", intelligence_floor=1.5)
    with pytest.raises(ValueError):
        AliasGroup("auto-chat", "chat", intelligence_weight=-1)
