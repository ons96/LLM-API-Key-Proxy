"""
Pytest configuration and shared fixtures for router tests.
"""

import pytest
import sys
import os
from pathlib import Path

# Add src to Python path for imports
project_root = Path(__file__).resolve().parent.parent
src_path = project_root / "src"
if str(src_path) not in sys.path:
    sys.path.insert(0, str(src_path))

# Prevent launcher from starting during tests
os.environ["SKIP_LAUNCHER"] = "true"
# Keep unit tests hermetic: don't merge the repo's real config/virtual_models.yaml
# over the mock router_models configs built by each test fixture.
os.environ["SKIP_REAL_VIRTUAL_MODELS"] = "true"
# Keep unit tests hermetic: don't apply the repo's real config/dead_providers.yaml
# blocklist to mock router configs (a blocked provider name in a fixture would be
# silently dropped by the _is_dead_candidate fast-skip in _get_candidates).
os.environ["SKIP_REAL_DEAD_PROVIDERS"] = "true"


@pytest.fixture(autouse=True)
def _isolated_telemetry(tmp_path, request):
    """Give every test a fresh telemetry DB.

    The telemetry manager is a process-global singleton backed by a SQLite file
    (default /tmp/llm_proxy_telemetry.db). Rate-limit hits recorded by one test
    (e.g. an error-injection test) persist there and are restored by later
    tests' routers, which silently blocks their mocked providers ("No suitable
    providers" / 503). Pointing the singleton at a fresh DB per test keeps
    tests independent.
    """
    if request.node.path.name in (
        "test_financial_test_isolation.py",
        "test_financial_safety.py",
    ):
        # Verifier self-tests and the pure financial kernel must run without
        # importing the application at all.
        yield
        return

    import rotator_library.telemetry as telemetry_mod

    telemetry_mod._telemetry_manager = telemetry_mod.TelemetryManager(
        str(tmp_path / "telemetry.db")
    )

    # Same hazard for the quota ledger: it is a process-global singleton on a
    # shared SQLite file, so a usage-cap 429 recorded by one test would hide
    # that provider from every router built by a later test. Fresh DB per test.
    from proxy_app.routing import quota_ledger as _quota_ledger_mod

    if _quota_ledger_mod._DEFAULT_LEDGER is not None:
        _quota_ledger_mod._DEFAULT_LEDGER.close()
    _quota_ledger_mod._DEFAULT_LEDGER = _quota_ledger_mod.QuotaLedger(
        tmp_path / "quota_ledger.db"
    )
    yield
    _quota_ledger_mod._DEFAULT_LEDGER.close()


@pytest.fixture
def sample_request():
    """Sample request for testing."""
    return {
        "model": "coding-smart",
        "messages": [
            {"role": "user", "content": "Write a Python function to reverse a string"}
        ],
        "temperature": 0.7,
        "max_tokens": 500
    }


@pytest.fixture
def sample_streaming_request():
    """Sample streaming request for testing."""
    return {
        "model": "coding-smart",
        "messages": [
            {"role": "user", "content": "Explain async/await in Python"}
        ],
        "stream": True,
        "temperature": 0.7
    }


@pytest.fixture
def sample_tools_request():
    """Sample request with tools for testing."""
    return {
        "model": "coding-smart",
        "messages": [
            {"role": "user", "content": "What's the weather in San Francisco?"}
        ],
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "description": "Get the current weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "location": {
                                "type": "string",
                                "description": "City name"
                            }
                        },
                        "required": ["location"]
                    }
                }
            }
        ]
    }


@pytest.fixture
def sample_vision_request():
    """Sample request with vision for testing."""
    return {
        "model": "coding-smart",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "What's in this image?"},
                    {
                        "type": "image_url",
                        "image_url": {
                            "url": "https://example.com/image.jpg"
                        }
                    }
                ]
            }
        ]
    }


# Configure pytest-asyncio
def pytest_configure(config):
    """Configure markers and test-only default storage after bootstrap admission."""
    if os.environ.get("FINANCIAL_TEST_SUITE") == "legacy":
        from financial_test_bootstrap import GUARD
        import importlib
        import tempfile

        if GUARD is None:
            raise RuntimeError("legacy verifier must install isolation before imports")
        for name in ("src.proxy_app.rate_limiter", "proxy_app.rate_limiter"):
            tracker = importlib.import_module(name).RateLimitTracker
            original = tracker.__init__

            def isolated_init(self, active_days_path=None, counters_path=None,
                              _original=original):
                if active_days_path is None:
                    directory = Path(tempfile.mkdtemp(prefix="rate-"))
                    active_days_path = directory / "active_days.json"
                _original(self, active_days_path, counters_path)

            tracker.__init__ = isolated_init

    config.addinivalue_line(
        "markers", "slow: marks tests as slow (deselect with '-m \"not slow\"')"
    )
    config.addinivalue_line(
        "markers", "integration: marks tests as integration tests"
    )
    config.addinivalue_line(
        "markers", "load: marks tests as load/stress tests"
    )


# Pytest asyncio configuration
@pytest.fixture(scope="session")
def event_loop_policy():
    """Set event loop policy for async tests."""
    import asyncio
    return asyncio.DefaultEventLoopPolicy()
