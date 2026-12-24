"""Tests for #1564: cache-affinity guardrails and chain backup rotation."""

from __future__ import annotations

import importlib.util
import os
import sys
import time
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(_ROOT / "src"))

from proxy_app.routing.chain_selector import (  # noqa: E402
    CACHE_MIN_INPUT_TOKENS,
    ChainSelector,
)
from proxy_app.routing.latency_predictor import Prediction  # noqa: E402
from proxy_app.routing.request_features import (  # noqa: E402
    Capabilities,
    RequestFeatures,
    TaskClass,
)
from proxy_app.routing.tier_classifier import Tier  # noqa: E402


def _features(**kw):
    defaults = dict(
        capabilities=Capabilities.TEXT,
        task_class=TaskClass.SHORT_QA,
        estimated_input_tokens=4000,
        image_count=0,
        file_count=0,
        tool_count=0,
        prompt_length_bucket="SHORT",
        text_char_count=80,
    )
    defaults.update(kw)
    return RequestFeatures(**defaults)


class _FakePredictor:
    def __init__(self, preds):
        self._preds = preds

    def predict_many(self, candidates, output_tokens=200):
        out = []
        for provider, model in candidates:
            p = self._preds.get((provider, model))
            if p:
                out.append(
                    Prediction(
                        provider=provider,
                        model=model,
                        e_time_ms=p[0],
                        ttft_ms=100,
                        tps=10.0,
                        p_fail=0.05,
                        confidence=p[1],
                        source="telemetry" if p[1] >= 0.7 else "default",
                    )
                )
        return out


CANDIDATES = [
    {"provider": "fast", "model": "fast-model", "priority": 1},
    {"provider": "warm", "model": "warm-model", "priority": 2},
]
SCORES = {"fast/fast-model": 0.55, "warm/warm-model": 0.60}


def _selector(scores=None, preds=None):
    predictor = _FakePredictor(preds) if preds is not None else None
    return ChainSelector(
        model_scores=SCORES if scores is None else scores,
        capabilities={},
        predictor=predictor,
    )


def test_short_prompt_ignores_warm_cache():
    sel = _selector(preds={("fast", "fast-model"): (500, 1.0), ("warm", "warm-model"): (550, 1.0)})
    res = sel.select(
        _features(estimated_input_tokens=CACHE_MIN_INPUT_TOKENS - 1),
        Tier.T2,
        CANDIDATES,
        warm_cache=("warm", "warm-model"),
    )
    assert res.chain[0].model == "fast-model"
    assert res.cache_decision == "ignored-short"


def test_long_prompt_keeps_warm_model_within_margin():
    sel = _selector(preds={("fast", "fast-model"): (500, 1.0), ("warm", "warm-model"): (550, 1.0)})
    res = sel.select(
        _features(estimated_input_tokens=4000),
        Tier.T2,
        CANDIDATES,
        warm_cache=("warm", "warm-model"),
    )
    assert res.chain[0].model == "warm-model"
    assert res.chain[0].reason == "cache-warm"
    assert res.cache_decision == "warm-kept"


def test_long_prompt_switches_when_warm_model_is_too_slow():
    sel = _selector(preds={("fast", "fast-model"): (500, 1.0), ("warm", "warm-model"): (1000, 1.0)})
    res = sel.select(
        _features(estimated_input_tokens=4000),
        Tier.T2,
        CANDIDATES,
        warm_cache=("warm", "warm-model"),
    )
    assert res.chain[0].model == "fast-model"
    assert res.cache_decision == "switched"


def test_warm_model_below_tier_floor_is_ignored():
    scores = {"fast/fast-model": 0.55, "warm/warm-model": 0.10}
    sel = _selector(scores=scores, preds={("fast", "fast-model"): (500, 1.0), ("warm", "warm-model"): (510, 1.0)})
    res = sel.select(
        _features(estimated_input_tokens=4000),
        Tier.T2,
        CANDIDATES,
        warm_cache=("warm", "warm-model"),
    )
    assert res.chain[0].model == "fast-model"
    assert res.cache_decision == "ignored-ineligible"


def test_static_fallback_long_prompt_keeps_warm_eligible_model():
    sel = _selector(preds=None)
    res = sel.select(
        _features(estimated_input_tokens=4000),
        Tier.T2,
        CANDIDATES,
        warm_cache=("warm", "warm-model"),
    )
    assert res.chain[0].model == "warm-model"
    assert res.static_fallback
    assert res.cache_decision == "warm-kept"


def test_static_fallback_short_prompt_ignores_warm_cache():
    sel = _selector(preds=None)
    res = sel.select(
        _features(estimated_input_tokens=100),
        Tier.T2,
        CANDIDATES,
        warm_cache=("warm", "warm-model"),
    )
    assert res.chain[0].model == "fast-model"
    assert res.cache_decision == "ignored-short"


def _load_reorder_chains():
    scripts = str(_ROOT / "scripts")
    if scripts not in sys.path:
        sys.path.insert(0, scripts)
    spec = importlib.util.spec_from_file_location(
        "reorder_chains_1564", _ROOT / "scripts" / "reorder_chains.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["reorder_chains_1564"] = module
    spec.loader.exec_module(module)
    return module


def test_prune_backups_keeps_newest_and_unrelated_files(tmp_path, monkeypatch):
    monkeypatch.delenv("REORDER_BACKUP_KEEP", raising=False)
    reorder_chains = _load_reorder_chains()
    config = tmp_path / "virtual_models.yaml"
    config.write_text("virtual_models: {}\n")
    now = time.time()
    for i in range(15):
        b = tmp_path / f"virtual_models.yaml.bak-{1000 + i}"
        b.write_text(f"old {i}\n")
        os.utime(b, (now - (15 - i) * 60, now - (15 - i) * 60))
    other = tmp_path / "other.yaml.bak-1"
    other.write_text("keep me\n")

    removed = reorder_chains.prune_backups(config, keep=10)

    assert removed == 5
    remaining = sorted(tmp_path.glob("virtual_models.yaml.bak*"))
    assert len(remaining) == 10
    names = {p.name for p in remaining}
    assert "virtual_models.yaml.bak-1014" in names
    assert "virtual_models.yaml.bak-1005" in names
    assert "virtual_models.yaml.bak-1000" not in names
    assert other.exists()
