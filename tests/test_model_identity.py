"""Tests for gateway -> upstream model identity resolution (#1443)."""

from __future__ import annotations

from pathlib import Path

import pytest

from proxy_app.routing import model_identity
from proxy_app.routing.latency_predictor import LatencyPredictor

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolver_with(prefix_map=None, explicit_map=None, gateway_providers=None, family_map=None):
    return model_identity.ModelIdentityResolver(
        prefix_map=prefix_map,
        explicit_map=explicit_map,
        gateway_providers=gateway_providers,
        family_map=family_map,
    )


# -- resolve() precedence ----------------------------------------------------


def test_explicit_mapping_wins_over_prefix_map() -> None:
    resolver = resolver_with(
        prefix_map={"glm/": "z-ai"},
        explicit_map={("gw", "glm/glm-5.2"): ("acme", "glm-5.2-turbo")},
        gateway_providers=frozenset({"gw"}),
    )

    identity = resolver.resolve("gw", "glm/glm-5.2")

    assert (identity.provider, identity.model) == ("acme", "glm-5.2-turbo")
    assert identity.confidence == 1.0
    assert identity.gateway_provider == "gw"
    assert identity.gateway_model == "glm/glm-5.2"


def test_non_gateway_provider_is_already_upstream() -> None:
    resolver = resolver_with(gateway_providers=frozenset({"gw"}))

    identity = resolver.resolve("groq", "llama-3.3-70b-versatile")

    assert (identity.provider, identity.model) == ("groq", "llama-3.3-70b-versatile")
    assert identity.confidence == 1.0


def test_gateway_provider_uses_prefix_map() -> None:
    resolver = resolver_with(
        prefix_map={"bbl/": "google"},
        gateway_providers=frozenset({"gw"}),
    )

    identity = resolver.resolve("gw", "bbl/gemini-3.5-flash")

    assert (identity.provider, identity.model) == ("google", "gemini-3.5-flash")
    assert identity.confidence == 0.8


def test_unknown_prefix_falls_back_to_provider_split() -> None:
    resolver = resolver_with(prefix_map={}, gateway_providers=frozenset({"gw"}))

    identity = resolver.resolve("gw", "cerebras/llama-3.1-8b")

    assert (identity.provider, identity.model) == ("cerebras", "llama-3.1-8b")
    assert identity.confidence == 0.6


def test_unparseable_model_stays_on_the_gateway() -> None:
    resolver = resolver_with(prefix_map={}, gateway_providers=frozenset({"gw"}))

    identity = resolver.resolve("gw", "some-model")

    assert (identity.provider, identity.model) == ("gw", "some-model")
    assert identity.confidence == 0.3


# -- model-name family inference ---------------------------------------------


def test_model_name_overrides_a_mixed_gateway_prefix() -> None:
    """`bbl/` carries both Gemini and GPT models, so the prefix alone is wrong."""
    resolver = resolver_with(
        prefix_map={"bbl/": "google"},
        gateway_providers=frozenset({"gw"}),
    )

    identity = resolver.resolve("gw", "bbl/gpt-5.5-mini")

    assert (identity.provider, identity.model) == ("openai", "gpt-5.5-mini")
    assert identity.confidence == 0.75


def test_model_name_separates_vendors_sharing_one_prefix() -> None:
    resolver = resolver_with(gateway_providers=frozenset({"freetheai"}))

    kimi = resolver.resolve("freetheai", "olm/kimi-k2.7-code")
    deepseek = resolver.resolve("freetheai", "olm/deepseek-v4-pro")

    assert (kimi.provider, kimi.model) == ("moonshot", "kimi-k2.7-code")
    assert (deepseek.provider, deepseek.model) == ("deepseek", "deepseek-v4-pro")


def test_model_name_infers_without_a_prefix() -> None:
    resolver = resolver_with(prefix_map={}, gateway_providers=frozenset({"gw"}))

    identity = resolver.resolve("gw", "Claude-Sonnet-4.5")

    assert (identity.provider, identity.model) == ("anthropic", "Claude-Sonnet-4.5")
    assert identity.confidence == 0.7


def test_agreeing_model_name_keeps_prefix_confidence() -> None:
    resolver = resolver_with(
        prefix_map={"bbl/": "google"},
        gateway_providers=frozenset({"gw"}),
    )

    identity = resolver.resolve("gw", "bbl/gemini-3.5-flash")

    assert (identity.provider, identity.model) == ("google", "gemini-3.5-flash")
    assert identity.confidence == 0.8


def test_unresolved_model_logs_a_warning(caplog) -> None:
    resolver = resolver_with(prefix_map={}, gateway_providers=frozenset({"gw"}))

    with caplog.at_level("WARNING", logger="proxy_app.routing.model_identity"):
        identity = resolver.resolve("gw", "house-special")

    assert identity.confidence == 0.3
    assert any("model identity unresolved" in r.message for r in caplog.records)


def test_get_unresolved_reports_low_confidence_pairs() -> None:
    resolver = resolver_with(
        prefix_map={"bbl/": "google"},
        gateway_providers=frozenset({"gw"}),
    )
    pairs = [("gw", "bbl/gemini-3.5-flash"), ("gw", "mystery-model")]

    unresolved = resolver.get_unresolved(pairs, min_confidence=0.5)

    assert unresolved == [("gw", "mystery-model")]
    assert set(resolver.resolve_many(pairs)) == set(pairs)


# -- loading from config -----------------------------------------------------


def test_from_config_loads_prefix_and_explicit_maps(tmp_path: Path) -> None:
    config = tmp_path / "model_identity.yaml"
    config.write_text(
        'prefix_map:\n  "bbl/": "google"\n'
        "explicit_map:\n"
        '  - gateway_provider: "freetheai"\n'
        '    gateway_model: "special"\n'
        '    upstream_provider: "acme"\n'
        '    upstream_model: "special-1"\n',
        encoding="utf-8",
    )

    resolver = model_identity.ModelIdentityResolver.from_config(str(tmp_path))

    assert resolver.resolve("freetheai", "bbl/gemini-3").provider == "google"
    assert resolver.resolve("freetheai", "special").provider == "acme"
    assert resolver.resolve("freetheai", "special").confidence == 1.0


def test_from_config_without_a_file_keeps_defaults(tmp_path: Path) -> None:
    resolver = model_identity.ModelIdentityResolver.from_config(str(tmp_path))

    assert resolver.resolve("freetheai", "glm/glm-5.2").provider == "z-ai"
    assert resolver.resolve("freetheai", "glm/glm-5.2").confidence == 0.8


def test_family_map_can_be_turned_off() -> None:
    resolver = resolver_with(
        prefix_map={"bbl/": "google"},
        gateway_providers=frozenset({"gw"}),
        family_map={},
    )

    identity = resolver.resolve("gw", "bbl/gpt-5.5-mini")

    assert (identity.provider, identity.model) == ("google", "gpt-5.5-mini")
    assert identity.confidence == 0.8


def test_from_config_ignores_malformed_entries(tmp_path: Path) -> None:
    config = tmp_path / "model_identity.yaml"
    config.write_text(
        "explicit_map:\n"
        '  - gateway_provider: "freetheai"\n'
        "    gateway_model: \"incomplete\"\n"
        '  - "not a mapping"\n'
        "prefix_map: not-a-dict\n",
        encoding="utf-8",
    )

    resolver = model_identity.ModelIdentityResolver.from_config(str(tmp_path))

    # The incomplete entry is dropped, so the default prefix map takes over.
    assert resolver.resolve("freetheai", "incomplete").confidence == 0.3


def test_default_config_dir_is_the_repository_config() -> None:
    """Regression: the fallback used to point at src/config, which never existed."""
    config_dir = Path(model_identity.default_config_dir())

    assert config_dir == REPO_ROOT / "config"
    assert (config_dir / "model_identity.yaml").is_file()


def test_get_resolver_loads_the_repository_mapping(monkeypatch) -> None:
    monkeypatch.setattr(model_identity, "_resolver", None)
    monkeypatch.delenv("PROXY_CONFIG_DIR", raising=False)

    identity = model_identity.get_resolver().resolve("blaze-free", "qwen3.7-plus-official")

    assert identity.confidence == 1.0
    assert (identity.provider, identity.model) == ("qwen", "qwen3.7-plus")


def test_proxy_config_dir_overrides_the_default(monkeypatch, tmp_path: Path) -> None:
    (tmp_path / "model_identity.yaml").write_text(
        'explicit_map:\n'
        '  - gateway_provider: "gw"\n'
        '    gateway_model: "m"\n'
        '    upstream_provider: "acme"\n'
        '    upstream_model: "m1"\n',
        encoding="utf-8",
    )
    monkeypatch.setenv("PROXY_CONFIG_DIR", str(tmp_path))

    assert model_identity.default_config_dir() == str(tmp_path)


# -- latency predictor integration -------------------------------------------


def test_predictor_looks_up_telemetry_by_upstream_key() -> None:
    resolver = resolver_with(
        prefix_map={"bbl/": "google"},
        gateway_providers=frozenset({"gw"}),
    )
    predictor = LatencyPredictor(identity_resolver=resolver)
    predictor._load_telemetry = lambda: {("google", "gemini-3.5-flash"): (50.0, 300.0, 0.02, 10)}
    predictor._load_leaderboard = lambda: {}
    predictor._load_speeds = lambda: {}

    prediction = predictor.predict("gw", "bbl/gemini-3.5-flash")

    assert prediction.source == "telemetry"
    assert prediction.tps == 50.0
    assert (prediction.upstream_provider, prediction.upstream_model) == (
        "google",
        "gemini-3.5-flash",
    )
    assert "upstream=google/gemini-3.5-flash" in prediction.to_debug_header()


def test_predictor_without_resolver_keys_by_gateway() -> None:
    predictor = LatencyPredictor()
    predictor._resolver_loaded = True
    predictor._identity_resolver = None
    predictor._load_telemetry = lambda: {("gw", "some-model"): (20.0, 100.0, 0.01, 5)}
    predictor._load_leaderboard = lambda: {}
    predictor._load_speeds = lambda: {}

    prediction = predictor.predict("gw", "some-model")

    assert prediction.source == "telemetry"
    assert prediction.upstream_provider in ("", "gw")
    assert "upstream=" not in prediction.to_debug_header()


def test_predictor_defaults_to_gateway_key_unchanged() -> None:
    predictor = LatencyPredictor()
    predictor._resolver_loaded = True
    predictor._identity_resolver = None
    predictor._load_telemetry = lambda: {}
    predictor._load_leaderboard = lambda: {}
    predictor._load_speeds = lambda: {}

    prediction = predictor.predict("groq", "llama-3.1-8b-instant")

    assert prediction.source == "default"
    assert (prediction.provider, prediction.model) == ("groq", "llama-3.1-8b-instant")


def test_debug_header_omits_identical_upstream() -> None:
    predictor = LatencyPredictor()
    predictor._resolver_loaded = True
    predictor._identity_resolver = None
    predictor._load_telemetry = lambda: {}
    predictor._load_leaderboard = lambda: {}
    predictor._load_speeds = lambda: {}

    header = predictor.predict("google", "gemini-3-flash").to_debug_header()

    assert header.startswith("google/gemini-3-flash ")
    assert "upstream=" not in header


def test_predictor_survives_a_broken_resolver() -> None:
    class Broken:
        def resolve(self, provider, model):
            raise RuntimeError("boom")

    predictor = LatencyPredictor(identity_resolver=Broken())
    predictor._load_telemetry = lambda: {("gw", "model"): (10.0, 200.0, 0.0, 5)}
    predictor._load_leaderboard = lambda: {}
    predictor._load_speeds = lambda: {}

    prediction = predictor.predict("gw", "model")

    assert prediction.source == "telemetry"
    assert (prediction.upstream_provider, prediction.upstream_model) == ("gw", "model")
