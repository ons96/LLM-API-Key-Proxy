"""Regression tests for #1440: a gutted config must not pass the verifier.

``config/virtual_models.yaml`` is the only file the meta-loop may rewrite. A
self-optimizing loop can legitimately shrink a fallback chain, and it can also
gut every chain to a single entry, which removes fallback entirely while the
file still validates as YAML. These tests pin the guard:

* the golden replay replays against the real virtual-model chains, so a chain
  that loses its fallback candidates fails a trace;
* the quality floor fails when the benchmark coverage of the chains collapses
  or when almost every chain becomes unverifiable;
* ``scripts/verify.py --config <gutted>`` therefore exits non-zero, while the
  committed config still exits 0.

The gutted config is generated from the real file at test time rather than
checked in, so the fixture cannot drift away from the config it is testing.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
CONFIG = REPO_ROOT / "config" / "virtual_models.yaml"
REPLAY = REPO_ROOT / "scripts" / "replay_routing.py"
FLOOR = REPO_ROOT / "scripts" / "quality_floor.py"
VERIFY = REPO_ROOT / "scripts" / "verify.py"
CONFIG_ENV_VAR = "VERIFIER_VIRTUAL_MODELS"


def gutted_config(tmp_path: Path) -> Path:
    """Write a copy of the config with every fallback chain cut to one entry."""
    data = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    chains = data["virtual_models"]
    for entry in chains.values():
        entry["fallback_chain"] = entry["fallback_chain"][:1]
    path = tmp_path / "virtual_models.gutted.yaml"
    path.write_text(yaml.safe_dump(data, sort_keys=False), encoding="utf-8")
    return path


def run(command, config: Path | None = None):
    """Run a verifier command, optionally pointed at an alternate config."""
    env = os.environ.copy()
    if config is not None:
        env[CONFIG_ENV_VAR] = str(config)
    return subprocess.run(
        command,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


def test_gutted_fixture_reduces_every_chain_to_one_entry(tmp_path):
    """The fixture must reduce chains, not empty them."""
    real = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))["virtual_models"]
    gutted = yaml.safe_load(
        gutted_config(tmp_path).read_text(encoding="utf-8")
    )["virtual_models"]
    assert gutted.keys() == real.keys()
    for name, entry in gutted.items():
        chain = entry["fallback_chain"]
        assert len(chain) == 1, f"{name} was not reduced to one entry"
        assert chain[0] == real[name]["fallback_chain"][0]


def test_replay_rejects_gutted_config(tmp_path):
    result = run([sys.executable, str(REPLAY)], config=gutted_config(tmp_path))
    output = result.stdout + result.stderr
    assert result.returncode != 0, f"replay accepted a gutted config:\n{output}"
    assert "golden replay: FAILED" in output, output


def test_quality_floor_rejects_gutted_config(tmp_path):
    result = run([sys.executable, str(FLOOR)], config=gutted_config(tmp_path))
    output = result.stdout + result.stderr
    assert result.returncode != 0, f"quality floor accepted a gutted config:\n{output}"
    assert "quality floor: FAILED" in output, output


def test_verify_rejects_gutted_config(tmp_path):
    """The verifier's exit code is the pass criterion the meta-loop trusts."""
    result = run(
        [sys.executable, str(VERIFY), "--config", str(gutted_config(tmp_path))],
        config=gutted_config(tmp_path),
    )
    output = result.stdout + result.stderr
    assert result.returncode != 0, f"verifier accepted a gutted config:\n{output}"
    assert "verifier: FAILED" in result.stderr, output


def test_replay_accepts_the_configured_config():
    result = run([sys.executable, str(REPLAY)], config=CONFIG)
    assert result.returncode == 0, result.stdout + result.stderr


def test_quality_floor_accepts_the_configured_config():
    result = run([sys.executable, str(FLOOR)], config=CONFIG)
    assert result.returncode == 0, result.stdout + result.stderr


def test_quality_floor_distinguishes_unknown_from_low():
    """Unknown quality stays a warning; only wholesale unknown is a failure."""
    result = run([sys.executable, str(FLOOR)], config=CONFIG)
    assert result.returncode == 0, result.stderr
    assert "no benchmark row, floor unverified" in result.stdout
