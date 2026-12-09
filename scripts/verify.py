#!/usr/bin/env python3
"""Immutable verifier (#1422).

The verifier is the authority for "does this change pass?". It runs three
pinned stages, after checking that the stages still answer the question they
were pinned to:

0. the golden input pin (``scripts/golden_lock.py``) - a golden input that
   changed without its SHA-256 pin changing in the same commit fails before any
   test runs (#1459),
1. the existing pytest suite (the same modules CI already gates on),
2. the golden routing replay (``scripts/replay_routing.py``),
3. the quality-floor check (``scripts/quality_floor.py``).

The verifier's own exit code is the sole pass criterion: 0 means every stage
passed, any non-zero exit means the change does not pass. The verifier and the
files it depends on are protected by ``.github/CODEOWNERS``, so changing them
requires human review.

``--config PATH`` points the config-dependent stages (golden replay and quality
floor) at another ``virtual_models.yaml``. It exists so the gutted-config
regression test can prove the verifier rejects a config whose fallback chains
were reduced to one entry (#1440); CI always runs against the committed config.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import List, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
VIRTUAL_MODELS_PATH = REPO_ROOT / "config" / "virtual_models.yaml"
CONFIG_ENV_VAR = "VERIFIER_VIRTUAL_MODELS"
PYTEST_TARGETS = [
    "tests/test_fault_injection.py",
    "tests/test_fallback_logic.py",
    "tests/test_chain_selector.py",
    "tests/test_chain_policy.py",
    "tests/test_free_only_mode.py",
    "tests/test_configuration.py",
    "tests/test_cooldown_policy.py",
    "tests/test_verifier_contract.py",
    "tests/test_protected_paths_gate.py",
    "tests/test_propose_policy.py",
    "tests/test_propose_policy_integration.py",
    "tests/test_propose_policy_malformed.py",
    "tests/test_meta_loop.py",
    "tests/test_meta_loop_config_surface.py",
    "tests/test_model_prices.py",
    "tests/test_loop_safety.py",
    "tests/test_telemetry_cost_null.py",
    "tests/test_policy_dispatch.py",
    "tests/test_replay_policy.py",
]


def run_stage(name: str, command: Sequence[str], env: dict | None = None) -> int:
    """Run one verifier stage and report its exit code."""
    print(f"--- verifier stage: {name}", flush=True)
    result = subprocess.run(list(command), cwd=REPO_ROOT, check=False, env=env)
    if result.returncode == 0:
        print(f"--- verifier stage: {name} OK", flush=True)
    else:
        print(
            f"--- verifier stage: {name} FAILED (exit {result.returncode})",
            file=sys.stderr,
            flush=True,
        )
    return result.returncode


def parse_args(args: Sequence[str]) -> tuple[List[str], Path]:
    """Split test targets from an optional ``--config`` override."""
    targets: List[str] = []
    config = VIRTUAL_MODELS_PATH
    index = 0
    while index < len(args):
        arg = args[index]
        if arg == "--config":
            index += 1
            if index >= len(args):
                raise SystemExit("verify: --config requires a path")
            config = Path(args[index])
        elif arg.startswith("--config="):
            config = Path(arg.split("=", 1)[1])
        elif arg.endswith(".py") and arg.startswith("tests/"):
            targets.append(arg)
        index += 1
    return targets, config


def main(argv: List[str]) -> int:
    """CLI entry point."""
    targets, config = parse_args(argv[1:])
    if targets:
        pytest_targets = targets
    else:
        pytest_targets = PYTEST_TARGETS

    config = config if config.is_absolute() else (REPO_ROOT / config)
    if not config.exists():
        print(f"verifier: FAILED\n  - missing config {config}", file=sys.stderr)
        return 1
    stage_env = dict(os.environ)
    stage_env[CONFIG_ENV_VAR] = str(config)
    print(f"verifier: virtual models config {config}", flush=True)

    failures = []
    pin_code = run_stage(
        "golden pin",
        [sys.executable, str(REPO_ROOT / "scripts" / "golden_lock.py")],
    )
    if pin_code != 0:
        failures.append(f"golden pin exited {pin_code}")

    pytest_code = run_stage(
        "pytest",
        [sys.executable, "-m", "pytest", "-q", *pytest_targets],
    )
    if pytest_code != 0:
        failures.append(f"pytest exited {pytest_code}")

    replay_code = run_stage(
        "golden replay",
        [sys.executable, str(REPO_ROOT / "scripts" / "replay_routing.py")],
        env=stage_env,
    )
    if replay_code != 0:
        failures.append(f"golden replay exited {replay_code}")

    policy_code = run_stage(
        "golden routing replay",
        [sys.executable, str(REPO_ROOT / "scripts" / "replay_policy.py")],
        env=stage_env,
    )
    if policy_code != 0:
        failures.append(f"golden routing replay exited {policy_code}")

    floor_code = run_stage(
        "quality floor",
        [sys.executable, str(REPO_ROOT / "scripts" / "quality_floor.py")],
        env=stage_env,
    )
    if floor_code != 0:
        failures.append(f"quality floor exited {floor_code}")

    if failures:
        print("verifier: FAILED", file=sys.stderr)
        for line in failures:
            print(f"  - {line}", file=sys.stderr)
        return 1

    print("verifier: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
