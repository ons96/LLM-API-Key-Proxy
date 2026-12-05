"""#380: context admission uses the model's window, not the provider family's.

The estimator half of #380 (tool schemas, tool-call arguments, output
allowance) is covered by ``test_routing_integrity_369.py``. These tests cover
the remaining acceptance point: a family-wide cap must not admit a request the
specific model cannot hold.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "src"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from proxy_app.router_core import RouterCore  # noqa: E402


def _router():
    router = RouterCore.__new__(RouterCore)
    router._providers_db_cache = None
    return router


def test_groq_8b_uses_its_own_8192_window():
    """Groq's family cap is 131072; the 8B model's window is 8192."""
    caps = {"groq": {"max_context_tokens": 131072}}
    assert _router()._model_context_limit(
        "groq", "llama-3.1-8b-instant", caps
    ) == 8192


def test_catalogue_model_context_beats_family_cap():
    caps = {"gemini": {"max_context_tokens": 131072}}
    assert _router()._model_context_limit(
        "gemini", "gemini-3-flash-preview", caps
    ) == 1000000


def test_unknown_model_falls_back_to_family_cap():
    caps = {"groq": {"max_context_tokens": 65536}}
    assert _router()._model_context_limit("groq", "no-such-model", caps) == 65536


def test_unknown_provider_defaults_to_8192():
    assert _router()._model_context_limit("mystery", "m", {}) == 8192


def test_limit_is_cached_per_provider_model():
    router = _router()
    caps = {"groq": {"max_context_tokens": 131072}}
    first = router._model_context_limit("groq", "llama-3.1-8b-instant", caps)
    # A later, wider family cap must not re-open the model's window.
    second = router._model_context_limit(
        "groq", "llama-3.1-8b-instant", {"groq": {"max_context_tokens": 999999}}
    )
    assert first == second == 8192


def test_fit_is_inclusive_at_the_limit():
    assert RouterCore._fits_context_window(8192, 8192) is True
    assert RouterCore._fits_context_window(8193, 8192) is False
