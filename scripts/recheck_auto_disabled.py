#!/usr/bin/env python3
"""Report-only probe for providers auto-disabled in router_config.yaml.

A provider with `_auto_disabled_reason` was disabled after a failed validation
(404, 429, 401, 403). It may work again later. This script probes one model per
such provider and writes a JSON report. It never edits router_config.yaml or
providers_database.yaml, so manual disables stay off and nothing goes live.

Usage:
    python3 scripts/recheck_auto_disabled.py
    python3 scripts/recheck_auto_disabled.py --max-models 2 --timeout 15
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ROUTER_CONFIG = _REPO_ROOT / "config" / "router_config.yaml"
DEFAULT_OUTPUT = _REPO_ROOT / "data" / "auto_disabled_recheck.json"
DEFAULT_ENV_FILE = _REPO_ROOT / ".env"
PROMPT = "Reply OK only."


def load_env_values(path: Path) -> Dict[str, str]:
    values: Dict[str, str] = {}
    try:
        lines = Path(path).read_text().splitlines()
    except OSError:
        return values
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, raw = line.split("=", 1)
        values[key.strip()] = raw.strip().strip('"').strip("'")
    return values


def select_targets(
    router_doc: Dict[str, Any],
    env_values: Dict[str, str],
    max_models: int = 1,
) -> List[Dict[str, Any]]:
    """Return probe targets for providers marked `_auto_disabled_reason`.

    Providers disabled without that marker are manual disables and are skipped.
    """
    targets: List[Dict[str, Any]] = []
    providers = router_doc.get("providers") or {}
    for provider_id, cfg in providers.items():
        if not isinstance(cfg, dict):
            continue
        if cfg.get("enabled", True) is not False:
            continue
        reason = cfg.get("_auto_disabled_reason")
        if not reason:
            continue
        base_url = str(cfg.get("base_url") or "").rstrip("/")
        env_var = str(cfg.get("env_var") or "")
        api_key = env_values.get(env_var) or os.environ.get(env_var, "")
        no_key = bool(cfg.get("no_api_key_required"))
        models = [
            str(model)
            for model in (cfg.get("free_tier_models") or [])
            if model and "auto" not in str(model).lower().rsplit("/", 1)[-1]
        ]
        if max_models and max_models > 0:
            models = models[:max_models]
        if not base_url:
            continue
        for model in models:
            targets.append(
                {
                    "provider": provider_id,
                    "model": model,
                    "base_url": base_url,
                    "api_key": api_key,
                    "has_key": bool(api_key or no_key),
                    "auto_disabled_reason": str(reason).replace("\n", " ").strip(),
                }
            )
    return targets


def probe_once(
    base_url: str,
    model: str,
    api_key: str,
    timeout: float = 20.0,
    opener: Callable[..., Any] = urllib.request.urlopen,
) -> Dict[str, Any]:
    url = base_url.rstrip("/") + "/chat/completions"
    body = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": PROMPT}],
            "max_tokens": 16,
            "temperature": 0,
            "stream": False,
        }
    ).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=body, headers=headers)
    started = time.time()
    try:
        with opener(request, timeout=timeout) as response:
            payload = response.read().decode("utf-8", "replace")
            latency_ms = round((time.time() - started) * 1000.0, 1)
            if response.status != 200:
                return {
                    "ok": False,
                    "status": response.status,
                    "reason": f"HTTP {response.status}",
                    "latency_ms": latency_ms,
                }
            data = json.loads(payload)
            message = ((data.get("choices") or [{}])[0].get("message")) or {}
            content = message.get("content")
            has_content = (isinstance(content, str) and bool(content.strip())) or bool(
                message.get("tool_calls")
            )
            return {
                "ok": has_content,
                "status": 200,
                "reason": "" if has_content else "empty_completion",
                "latency_ms": latency_ms,
            }
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "replace")[:160]
        text = " ".join(text.split())
        return {
            "ok": False,
            "status": exc.code,
            "reason": f"HTTP {exc.code}: {text}".strip(),
            "latency_ms": round((time.time() - started) * 1000.0, 1),
        }
    except Exception as exc:
        return {
            "ok": False,
            "status": None,
            "reason": f"{type(exc).__name__}: {exc}"[:200],
            "latency_ms": round((time.time() - started) * 1000.0, 1),
        }


def run_recheck(
    router_config_path: Path = DEFAULT_ROUTER_CONFIG,
    output_path: Optional[Path] = DEFAULT_OUTPUT,
    env_path: Optional[Path] = DEFAULT_ENV_FILE,
    keys: Optional[Dict[str, str]] = None,
    max_models: int = 1,
    timeout: float = 20.0,
    probe_fn: Optional[Callable[[str, str, str, float], Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Probe auto-disabled providers and write a report. Never edits config."""
    router_path = Path(router_config_path)
    doc = yaml.safe_load(router_path.read_text()) or {}
    env_values = dict(keys) if keys is not None else (
        load_env_values(env_path) if env_path else {}
    )
    targets = select_targets(doc, env_values, max_models=max_models)
    results: List[Dict[str, Any]] = []
    for target in targets:
        if not target["has_key"]:
            result = {
                "ok": False,
                "status": None,
                "reason": "missing_provider_key",
                "latency_ms": None,
            }
        elif probe_fn is not None:
            result = probe_fn(
                target["base_url"], target["model"], target["api_key"], timeout
            )
        else:
            result = probe_once(
                target["base_url"], target["model"], target["api_key"], timeout
            )
        results.append(
            {
                "provider": target["provider"],
                "model": target["model"],
                "auto_disabled_reason": target["auto_disabled_reason"],
                "ok": bool(result.get("ok")),
                "status": result.get("status"),
                "reason": result.get("reason", ""),
                "latency_ms": result.get("latency_ms"),
            }
        )

    manual_disabled = sorted(
        str(provider_id)
        for provider_id, cfg in (doc.get("providers") or {}).items()
        if isinstance(cfg, dict)
        and cfg.get("enabled", True) is False
        and not cfg.get("_auto_disabled_reason")
    )
    auto_disabled = {
        str(provider_id)
        for provider_id, cfg in (doc.get("providers") or {}).items()
        if isinstance(cfg, dict)
        and cfg.get("enabled", True) is False
        and cfg.get("_auto_disabled_reason")
    }
    probed = {row["provider"] for row in results}
    report: Dict[str, Any] = {
        "checked_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "router_config": str(router_path),
        "report_only": True,
        "manual_disabled_skipped": manual_disabled,
        "skipped_no_models": sorted(auto_disabled - probed),
        "results": results,
        "recovered_candidates": [
            f"{row['provider']}/{row['model']}" for row in results if row["ok"]
        ],
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = out.with_suffix(out.suffix + ".tmp")
        tmp.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        tmp.replace(out)
    return report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Report-only probe of auto-disabled providers"
    )
    parser.add_argument(
        "--router-config", type=Path, default=DEFAULT_ROUTER_CONFIG
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-models", type=int, default=1)
    parser.add_argument("--timeout", type=float, default=20.0)
    args = parser.parse_args(argv)
    try:
        report = run_recheck(
            router_config_path=args.router_config,
            output_path=args.output,
            max_models=args.max_models,
            timeout=args.timeout,
        )
    except Exception as exc:
        print(f"recheck failed: {exc}", file=sys.stderr)
        return 1
    results = report["results"]
    recovered = report["recovered_candidates"]
    print(
        f"checked {len(results)} auto-disabled model(s); "
        f"recovered {len(recovered)}; wrote {args.output}"
    )
    if report.get("skipped_no_models"):
        print(
            "  skipped (no models listed): "
            + ", ".join(report["skipped_no_models"])
        )
    for row in results:
        state = "OK" if row["ok"] else "FAIL"
        print(
            f"  {state} {row['provider']}/{row['model']} "
            f"was: {row['auto_disabled_reason']} now: {row['reason'] or 'ok'}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
