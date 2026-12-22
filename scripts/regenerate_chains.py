#!/usr/bin/env python3
"""
Chain-regeneration runner (task-board #928).

One cycle:
  1. Build a candidate pool from providers_database.yaml (every free_model of
     enabled + free_tier providers).
  2. For each live virtual model in virtual_models.yaml, add candidates whose
     model capabilities match the chain family. Candidates found in the
     benchmark rankings are scored with generate_virtual_models.WEIGHTS +
     calculate_score and must clear the family min_score floor; unranked
     candidates (i.e. brand-new providers) bootstrap onto the tail, where
     reorder_chains keeps them after telemetry-proven entries.
  3. Merged chains go through chain_policy.sanitize_chain (blocked filter,
     dedup, direct-free-fallback guarantee, renumber).
  4. The merged config feeds reorder_chains.reorder_config for live-telemetry
     ordering, then (only with --apply) replaces config/virtual_models.yaml
     atomically, with a timestamped backup.

Dry-run is the DEFAULT: nothing outside a temp dir is written unless --apply
is passed (#928 AC). Telemetry DB default comes from reorder_chains — the
durable repo data/ path, never /dev/shm (reboot-wiped tmpfs made reorder a
no-op; gateway-writer alignment is operator follow-up #758).

Usage:
    python scripts/regenerate_chains.py            # dry-run, print plan
    python scripts/regenerate_chains.py --apply    # write config (backed up)

Exit codes:
    0 = cycle ran and changed something (candidates added and/or reordered)
    1 = input/config error
    2 = cycle ran, nothing to change
"""

from __future__ import annotations

import argparse
import concurrent.futures
import copy
import json
import logging
import os
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Set, Tuple

import yaml

_REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_REPO_ROOT / "scripts"))

import chain_policy  # noqa: E402
import generate_virtual_models as gvm  # noqa: E402
import reorder_chains  # noqa: E402

logger = logging.getLogger("regenerate_chains")

DEFAULT_CONFIG_PATH = reorder_chains.DEFAULT_CONFIG_PATH
DEFAULT_PROVIDERS_DB = _REPO_ROOT / "config" / "providers_database.yaml"
DEFAULT_POLICY_PATH = chain_policy.DEFAULT_POLICY_PATH
DEFAULT_ROUTER_CONFIG = _REPO_ROOT / "config" / "router_config.yaml"
DEFAULT_TASK_TIMINGS_PATH = _REPO_ROOT / "data" / "chain_probe_timings.json"
_SOFT_FAILURE_KINDS = (
    "timeout",
    "rate_limited",
    "upstream_error",
    "provider_unreachable",
)
_IMAGE_MODEL_MARKERS = ("image", "imagen", "dall-e")

# Per-VM score floors, mirroring generate_virtual_models.generate_virtual_models_yaml
# thresholds. Unmapped VM names default to 0.30 (ponytail: single default floor;
# per-VM overrides only if a chain demonstratively drifts).
MIN_SCORES = {
    "coding-elite": 0.5,
    "coding-smart": 0.35,
    "coding-fast": 0.3,
    "chat-elite": 0.5,
    "chat-smart": 0.4,
    "chat-fast": 0.3,
    "chat-rp": 0.15,
}
DEFAULT_MIN_SCORE = 0.30


def family_for(vm_name: str) -> Tuple[str, str, float, int]:
    """Resolve (weights key, required capability, min_score, chain cap).

    ponytail: prefix mapping keeps the 17 live chain names (agent-*, auto,
    glm5-elite, title-fast, ...) working without a config table; exact names
    reuse generate_virtual_models.WEIGHTS directly.
    """
    if vm_name == "title-fast":
        # Title generation: speed only; no intelligence floor.
        return "chat-fast", "chat", 0.0, 15
    if vm_name in gvm.WEIGHTS:
        weights_key = vm_name
    elif vm_name.startswith("coding") or vm_name.startswith("agent"):
        weights_key = "coding-smart"
    elif vm_name.endswith("-rp"):
        weights_key = "chat-rp"
    else:
        weights_key = "chat-smart"
    if vm_name.startswith("coding"):
        capability = "code"
    elif vm_name.startswith("agent"):
        capability = "tools"
    else:
        capability = "chat"
    cap = 20 if weights_key == "chat-rp" else 30
    return weights_key, capability, MIN_SCORES.get(vm_name, DEFAULT_MIN_SCORE), cap


def load_disabled_providers(router_config_path: Path) -> Set[str]:
    """Providers that router_config.yaml explicitly disables."""
    path = Path(router_config_path)
    if not path.exists():
        return set()
    try:
        doc = yaml.safe_load(path.read_text()) or {}
    except Exception as exc:
        logger.warning("could not read router config %s: %r", path, exc)
        return set()
    providers = doc.get("providers") or {}
    return {
        str(pid)
        for pid, cfg in providers.items()
        if isinstance(cfg, dict) and cfg.get("enabled", True) is False
    }


def is_text_model_id(model_id: str) -> bool:
    text = str(model_id or "").lower()
    return not any(marker in text for marker in _IMAGE_MODEL_MARKERS)


def _fetch_cliproxy_models(router_config_path: Path, timeout: float = 5.0) -> List[str]:
    """Read the local CLIProxyAPI /v1/models list."""
    path = Path(router_config_path)
    if not path.exists():
        return []
    try:
        doc = yaml.safe_load(path.read_text()) or {}
        cfg = (doc.get("providers") or {}).get("cliproxyapi") or {}
        if not isinstance(cfg, dict) or not cfg.get("enabled", True):
            return []
        base = str(cfg.get("base_url") or "").rstrip("/")
        if not base:
            return []
        req = urllib.request.Request(
            base + "/models", headers={"Accept": "application/json"}
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", "replace"))
        return [
            str(item.get("id")).strip()
            for item in (data.get("data") or [])
            if isinstance(item, dict) and item.get("id")
        ]
    except Exception as exc:
        logger.info("cliproxyapi model discovery failed: %r", exc)
        return []


def load_cliproxyapi_candidates(
    router_config_path: Optional[Path] = None,
    model_ids: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Build chat/code/tools candidates for cliproxyapi text models."""
    ids = list(model_ids) if model_ids is not None else _fetch_cliproxy_models(
        router_config_path or DEFAULT_ROUTER_CONFIG
    )
    candidates: List[Dict[str, Any]] = []
    seen = set()
    for raw in ids:
        model_id = str(raw).strip()
        if not model_id or not is_text_model_id(model_id) or model_id in seen:
            continue
        seen.add(model_id)
        candidates.append(
            {
                "provider": "cliproxyapi",
                "model": model_id,
                "capabilities": ["chat", "code", "tools"],
                "context": 0,
                "tps": 0,
            }
        )
    return candidates


def _merge_candidates(
    base: List[Dict[str, Any]], extra: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    merged = list(base)
    seen = {
        chain_policy.candidate_key(c.get("provider"), c.get("model")) for c in base
    }
    for cand in extra:
        key = chain_policy.candidate_key(cand.get("provider"), cand.get("model"))
        if key in seen:
            continue
        seen.add(key)
        merged.append(cand)
    return merged


def load_db_candidates(
    db_path: Path, disabled_providers: Optional[Set[str]] = None
) -> List[Dict[str, Any]]:
    """providers_database.yaml -> flat candidate list.

    Guards against explicitly-null YAML lists (capabilities: null was a live
    gateway crasher — see repo gotcha); treats null as empty.
    """
    disabled = {str(p) for p in (disabled_providers or set())}
    doc = yaml.safe_load(Path(db_path).read_text()) or {}
    candidates: List[Dict[str, Any]] = []
    for p in doc.get("providers") or []:
        if not isinstance(p, dict):
            continue
        if not p.get("enabled", False) or not p.get("free_tier", False):
            continue
        provider_id = str(p.get("id", "")).strip()
        if not provider_id or provider_id in disabled:
            continue
        provider_caps = [str(c).lower() for c in (p.get("capabilities") or [])]
        for m in p.get("free_models") or []:
            if not isinstance(m, dict) or not m.get("id"):
                continue
            model_caps = [str(c).lower() for c in (m.get("capabilities") or [])]
            candidates.append(
                {
                    "provider": provider_id,
                    "model": str(m["id"]).strip(),
                    "capabilities": model_caps or provider_caps,
                    "context": m.get("context", 0),
                    "tps": m.get("tps", 0),
                }
            )
    logger.info("loaded %d DB candidates from %s", len(candidates), db_path)
    return candidates


def _ranked_metrics(models: List[Dict[str, Any]]) -> Tuple[Dict[str, Dict], Dict[str, Dict]]:
    """Rankings rows -> (by "provider/model" exact key, by bare model key)."""
    by_exact: Dict[str, Dict] = {}
    by_model: Dict[str, Dict] = {}
    for m in models:
        mid = m.get("id", "")
        if not mid:
            continue
        by_exact[mid] = m
        by_model.setdefault(mid.rsplit("/", 1)[-1].lower(), m)
    return by_exact, by_model


def merge_candidates_for_vm(
    vm_name: str,
    model_cfg: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    coding_maps: Tuple[Dict[str, Dict], Dict[str, Dict]],
    chat_maps: Tuple[Dict[str, Dict], Dict[str, Dict]],
    policy: Dict[str, Any],
    exclude_keys: Optional[Set[Tuple[str, str]]] = None,
    disabled_providers: Optional[Set[str]] = None,
    soft_keys: Optional[Set[Tuple[str, str]]] = None,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Extend one virtual model's chain with policy-safe DB candidates.

    Returns (new_chain, log_lines). Existing entries always keep their
    relative head positions; new candidates append after them. Below-floor
    candidates still fill spare capacity so each chain keeps a wide pool.
    """
    weights_key, required_cap, min_score, cap = family_for(vm_name)
    chain = model_cfg.get("fallback_chain") or []
    excluded = exclude_keys or set()
    disabled = {str(p) for p in (disabled_providers or set())}
    soft = soft_keys or set()
    existing_keys = {
        chain_policy.candidate_key(c.get("provider"), c.get("model")) for c in chain
    }

    is_coding = required_cap in ("code", "tools")
    by_exact, by_model = coding_maps if is_coding else chat_maps

    scored: List[Tuple[float, Dict[str, Any]]] = []
    below_floor: List[Tuple[float, Dict[str, Any]]] = []
    bootstrap: List[Dict[str, Any]] = []
    seen = set()
    log_lines: List[str] = []
    for cand in candidates:
        if required_cap not in cand["capabilities"]:
            continue
        if str(cand.get("provider")) in disabled:
            continue
        key = chain_policy.candidate_key(cand["provider"], cand["model"])
        if key in existing_keys or key in seen or key in excluded:
            continue
        if chain_policy.blocked_reason(cand["provider"], cand["model"], policy):
            continue
        seen.add(key)
        exact = by_exact.get(f"{cand['provider']}/{cand['model']}")
        metrics = exact or by_model.get(cand["model"].lower())
        if metrics:
            score = gvm.calculate_score(metrics, gvm.WEIGHTS[weights_key])
            if score >= min_score:
                scored.append((score, cand))
            else:
                below_floor.append((score, cand))
                log_lines.append(
                    f"[{vm_name}] keep {cand['provider']}/{cand['model']}: "
                    f"score {score:.2f} < min {min_score} (spare capacity)"
                )
        else:
            bootstrap.append(cand)

    existing_healthy: List[Dict[str, Any]] = []
    existing_soft: List[Dict[str, Any]] = []
    for c in chain:
        key = chain_policy.candidate_key(c.get("provider"), c.get("model"))
        if key in excluded:
            continue
        if str(c.get("provider")) in disabled:
            continue
        copied = dict(c)
        copied.pop("last_resort", None)
        if key in soft:
            existing_soft.append(copied)
        else:
            existing_healthy.append(copied)

    scored.sort(key=lambda t: (-t[0], t[1]["provider"], t[1]["model"]))
    below_floor.sort(key=lambda t: (-t[0], t[1]["provider"], t[1]["model"]))
    new_healthy: List[Dict[str, Any]] = []
    new_soft: List[Dict[str, Any]] = []
    ordered_new: List[Tuple[str, Dict[str, Any]]] = (
        [("scored", cand) for _, cand in scored]
        + [("below floor", cand) for _, cand in below_floor]
        + [("bootstrap", cand) for cand in bootstrap]
    )
    for label, cand in ordered_new:
        key = chain_policy.candidate_key(cand["provider"], cand["model"])
        entry = {
            "provider": cand["provider"],
            "model": cand["model"],
            "reasoning_effort": "None",
        }
        if key in soft:
            new_soft.append(entry)
        else:
            new_healthy.append(entry)
        log_lines.append(
            f"[{vm_name}] +candidate {cand['provider']}/{cand['model']} ({label})"
        )

    merged = existing_healthy + new_healthy + existing_soft + new_soft
    max_entries = max(len(chain), cap)
    new_chain = chain_policy.sanitize_chain(merged, policy, max_entries=max_entries)
    return new_chain, log_lines


def build_merged_doc(
    live_doc: Dict[str, Any],
    candidates: List[Dict[str, Any]],
    coding_rankings_path: Optional[Path],
    chat_rankings_path: Optional[Path],
    policy: Dict[str, Any],
    exclude_keys: Optional[Set[Tuple[str, str]]] = None,
    disabled_providers: Optional[Set[str]] = None,
    soft_keys: Optional[Set[Tuple[str, str]]] = None,
) -> Tuple[Dict[str, Any], Dict[str, List[str]], List[str]]:
    """Merge DB candidates into every eligible live virtual model.

    Skips policy-fixed static virtual models (e.g. safe-coding, #405) so the
    regeneration pipeline never mutates operator-pinned chains.
    Returns (merged_doc, added_per_vm, log_lines).
    """
    coding_maps = _ranked_metrics(gvm.load_coding_models(coding_rankings_path))
    chat_maps = _ranked_metrics(gvm.load_chat_models(chat_rankings_path))
    static_vms = reorder_chains.load_static_virtual_models(
        reorder_chains.STATIC_VIRTUAL_MODELS_PATH
    )

    merged_doc = dict(live_doc)
    virtual_models = dict(live_doc.get("virtual_models") or {})
    added_per_vm: Dict[str, List[str]] = {}
    log_lines: List[str] = []

    # Title-fast is built to be tiny and quick. Seed it with every live chain
    # entry too (for example cliproxyapi/gemini-2.5-flash), so it is not
    # limited to providers_database.yaml rows.
    title_seed_candidates = list(candidates)
    if "title-fast" in virtual_models:
        seen_candidate_keys = {
            chain_policy.candidate_key(c.get("provider"), c.get("model"))
            for c in candidates
        }
        for other_name, other_cfg in virtual_models.items():
            if (
                other_name == "title-fast"
                or other_name in static_vms
                or not isinstance(other_cfg, dict)
            ):
                continue
            for entry in other_cfg.get("fallback_chain") or []:
                if not isinstance(entry, dict):
                    continue
                if str(entry.get("provider")) in (disabled_providers or set()):
                    continue
                key = chain_policy.candidate_key(
                    entry.get("provider"), entry.get("model")
                )
                if key in seen_candidate_keys:
                    continue
                seen_candidate_keys.add(key)
                title_seed_candidates.append(
                    {
                        "provider": entry.get("provider"),
                        "model": entry.get("model"),
                        "capabilities": ["chat"],
                        "context": 0,
                        "tps": 0,
                    }
                )

    for vm_name, model_cfg in virtual_models.items():
        if vm_name in static_vms:
            log_lines.append(f"[{vm_name}] skipped (static/policy-fixed)")
            continue
        if not isinstance(model_cfg, dict):
            continue
        vm_candidates = (
            title_seed_candidates if vm_name == "title-fast" else candidates
        )
        new_chain, vm_log = merge_candidates_for_vm(
            vm_name,
            model_cfg,
            vm_candidates,
            coding_maps,
            chat_maps,
            policy,
            exclude_keys=exclude_keys,
            disabled_providers=disabled_providers,
            soft_keys=soft_keys,
        )
        log_lines.extend(vm_log)
        before = {
            chain_policy.candidate_key(c.get("provider"), c.get("model"))
            for c in (model_cfg.get("fallback_chain") or [])
        }
        added = [
            f"{c['provider']}/{c['model']}"
            for c in new_chain
            if chain_policy.candidate_key(c.get("provider"), c.get("model")) not in before
        ]
        if added:
            added_per_vm[vm_name] = added
        virtual_models[vm_name] = dict(model_cfg, fallback_chain=new_chain)

    merged_doc["virtual_models"] = virtual_models
    return merged_doc, added_per_vm, log_lines


# ---------------------------------------------------------------------------
# Live per-model health check (task: prune dead models, never whole providers
# unless every probed model of that provider fails with a provider-wide error)
# ---------------------------------------------------------------------------

_HEALTH_PROMPT = "Reply OK only."
_CODING_PROMPT = (
    "Write a Python function named add(a, b) that returns a + b. "
    "Return only the code."
)
_DEPRECATION_MARKERS = (
    "no longer available",
    "no longer supported",
    "is deprecated",
    "has been deprecated",
    "please switch to",
)
_TRANSPORT_MARKERS = (
    "connection error",
    "connectionerror",
    "apiconnectionerror",
    "connection refused",
    "connectionrefused",
    "connection reset",
    "name or service not known",
    "nodename nor servname",
    "temporary failure in name resolution",
    "network is unreachable",
    "no route to host",
    "certificate verify failed",
    "server disconnected",
    "remotedisconnected",
)
_AUTH_PROVIDER_MARKERS = (
    "invalid api key",
    "invalid_api_key",
    "api key not valid",
    "unauthorized",
)


def load_proxy_api_key(env_path: Optional[Path] = None) -> Optional[str]:
    """Read PROXY_API_KEY from the environment or the repo .env file."""
    value = os.environ.get("PROXY_API_KEY")
    if value:
        return value.strip().strip('"').strip("'")
    path = env_path or (_REPO_ROOT / ".env")
    try:
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, raw = line.split("=", 1)
            if key.strip() == "PROXY_API_KEY":
                cleaned = raw.strip().strip('"').strip("'")
                return cleaned or None
    except OSError:
        pass
    return None


def classify_health_failure(status_code: Optional[int], body: str) -> str:
    """Map one failed probe to a short reason. Provider-wide only for
    transport failures or provider authentication failures."""
    text = (body or "").lower()
    if any(marker in text for marker in _TRANSPORT_MARKERS):
        return "provider_unreachable"
    if status_code == 401 or any(marker in text for marker in _AUTH_PROVIDER_MARKERS):
        return "provider_auth"
    if status_code == 402:
        return "credit_or_quota"
    if (
        "this key has $" in text
        or "top up" in text
        or "top-up" in text
        or "insufficient" in text
        or "quota" in text
        or "credit" in text
    ):
        return "credit_or_quota"
    if "daily" in text and "limit" in text:
        return "daily_limit"
    if status_code in (404, 410) or any(
        marker in text
        for marker in ("model not found", "does not exist", "unsupported model")
    ):
        return "model_gone"
    if status_code == 429:
        return "rate_limited"
    if status_code == 403:
        return "forbidden"
    if status_code is not None and status_code >= 500:
        return "upstream_error"
    return f"http_{status_code}" if status_code is not None else "error"


def is_soft_failure(reason: str) -> bool:
    """True when a failed probe may work later under lighter traffic."""
    kind = str(reason or "").lower().split(" (", 1)[0].strip()
    return kind in _SOFT_FAILURE_KINDS


def _probe_model_once(
    provider: str,
    model: str,
    gateway_url: str,
    api_key: str,
    timeout: float,
    prompt: str,
    max_tokens: int,
) -> Dict[str, Any]:
    url = gateway_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps(
        {
            "model": f"{provider}/{model}",
            "messages": [{"role": "user", "content": prompt}],
            # Reasoning models spend tokens on hidden reasoning before content;
            # 64 tokens gives them room to return a real visible answer.
            "max_tokens": max_tokens,
            "temperature": 0,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
    )
    started = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            payload = resp.read()
            latency_ms = round((time.time() - started) * 1000.0, 1)
            if resp.status == 200:
                try:
                    data = json.loads(payload.decode("utf-8", "replace"))
                    choice = (data.get("choices") or [{}])[0]
                    message = choice.get("message") or {}
                    content = message.get("content")
                    tool_calls = message.get("tool_calls")
                    has_text = isinstance(content, str) and bool(content.strip())
                    if not has_text and not tool_calls:
                        return {
                            "ok": False,
                            "latency_ms": latency_ms,
                            "reason": "empty_completion",
                        }
                    visible = (content or "").lower()
                    if any(marker in visible for marker in _DEPRECATION_MARKERS):
                        return {
                            "ok": False,
                            "latency_ms": latency_ms,
                            "reason": "model_gone (deprecated response)",
                        }
                    usage = data.get("usage") or {}
                    details = usage.get("completion_tokens_details") or {}
                    reasoning = bool(
                        message.get("reasoning")
                        or message.get("reasoning_content")
                        or (details.get("reasoning_tokens") or 0) > 0
                    )
                except (ValueError, AttributeError, TypeError):
                    return {
                        "ok": False,
                        "latency_ms": latency_ms,
                        "reason": "invalid_json",
                    }
                return {
                    "ok": True,
                    "latency_ms": latency_ms,
                    "reason": "",
                    "reasoning": reasoning,
                }
            reason = classify_health_failure(resp.status, payload.decode("utf-8", "replace"))
            return {
                "ok": False,
                "latency_ms": latency_ms,
                "reason": f"{reason} (HTTP {resp.status})",
                "provider_wide": reason in ("provider_unreachable", "provider_auth"),
            }
    except urllib.error.HTTPError as exc:
        text = exc.read().decode("utf-8", "replace")
        reason = classify_health_failure(exc.code, text)
        return {
            "ok": False,
            "latency_ms": round((time.time() - started) * 1000.0, 1),
            "reason": f"{reason} (HTTP {exc.code})",
            "provider_wide": reason in ("provider_unreachable", "provider_auth"),
        }
    except Exception as exc:
        message = str(exc).lower()
        if "connection refused" in message or "connectionreset" in message:
            return {
                "ok": False,
                "latency_ms": None,
                "reason": "gateway_unreachable",
                "gateway_unreachable": True,
            }
        if "timed out" in message or "timeout" in message:
            return {"ok": False, "latency_ms": None, "reason": "timeout"}
        return {
            "ok": False,
            "latency_ms": None,
            "reason": f"error: {type(exc).__name__}",
        }


def probe_model(
    provider: str,
    model: str,
    gateway_url: str,
    api_key: str,
    timeout: float = 20.0,
    prompt: str = _HEALTH_PROMPT,
    max_tokens: int = 64,
    retries: int = 1,
) -> Dict[str, Any]:
    """Probe one model; retry once on timeout or upstream 5xx."""
    last: Dict[str, Any] = {}
    for attempt in range(max(0, int(retries)) + 1):
        result = _probe_model_once(
            provider, model, gateway_url, api_key, timeout, prompt, max_tokens
        )
        result["attempts"] = attempt + 1
        last = result
        if result.get("ok"):
            return result
        kind = str(result.get("reason") or "").split(" (", 1)[0].strip()
        if kind not in ("timeout", "upstream_error") or attempt >= retries:
            return result
    return last


def probe_task_timing(
    provider: str,
    model: str,
    gateway_url: str,
    api_key: str,
    timeout: float = 20.0,
) -> Dict[str, Any]:
    """Measure one normal coding-task response for the time-per-task rank."""
    result = probe_model(
        provider,
        model,
        gateway_url,
        api_key,
        timeout=timeout,
        prompt=_CODING_PROMPT,
        max_tokens=64,
        retries=0,
    )
    return {
        "ok": bool(result.get("ok")),
        "latency_ms": result.get("latency_ms"),
        "reason": result.get("reason", ""),
    }


def _gateway_healthy(gateway_url: str, timeout: float = 15.0) -> bool:
    try:
        with urllib.request.urlopen(
            gateway_url.rstrip("/") + "/health", timeout=timeout
        ) as resp:
            return resp.status == 200
    except Exception:
        return False


def run_health_check(
    pairs: Iterable[Tuple[str, str]],
    gateway_url: str,
    api_key: Optional[str],
    timeout: float = 20.0,
    workers: int = 4,
    probe_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Probe each unique provider/model pair once. Results are keyed by the
    normalized chain_policy key so callers can filter entries directly."""
    unique: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for provider, model in pairs:
        key = chain_policy.candidate_key(provider, model)
        unique.setdefault(key, (str(provider), str(model)))

    empty: Dict[str, Any] = {
        "available": False,
        "reason": "",
        "results": {},
        "provider_down": set(),
    }
    if not unique:
        return dict(empty, available=True, reason="no candidates")
    if probe_fn is None:
        if not api_key:
            return dict(empty, reason="PROXY_API_KEY not found")
        if not _gateway_healthy(gateway_url):
            return dict(empty, reason="gateway /health unavailable")

    def _one(item: Tuple[Tuple[str, str], Tuple[str, str]]):
        key, (provider, model) = item
        if probe_fn is not None:
            result = probe_fn(provider, model, gateway_url, api_key, timeout)
        else:
            result = probe_model(provider, model, gateway_url, api_key, timeout)
        if not isinstance(result, dict):
            result = {"ok": bool(result)}
        result.setdefault("ok", False)
        result.setdefault("reason", "" if result.get("ok") else "unhealthy")
        result.setdefault("latency_ms", None)
        result.setdefault("reasoning", False)
        return key, result

    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, min(int(workers), 16))
    ) as executor:
        for key, result in executor.map(_one, unique.items()):
            results[key] = result

    if any(r.get("gateway_unreachable") for r in results.values()):
        return dict(empty, reason="gateway became unreachable during health check")
    if not any(r.get("ok") for r in results.values()):
        return dict(empty, reason="no healthy probe results (gateway/provider outage?)")

    # Certainty rule: mark a provider down only when every probed model of
    # that provider failed with a provider-wide error (transport/auth).
    by_provider: Dict[str, List[Dict[str, Any]]] = {}
    for key, result in results.items():
        by_provider.setdefault(key[0], []).append(result)
    provider_down: Set[str] = set()
    for provider, rows in by_provider.items():
        if rows and all(
            (not row.get("ok")) and row.get("provider_wide") for row in rows
        ):
            provider_down.add(provider)
    return {
        "available": True,
        "reason": "",
        "results": results,
        "provider_down": provider_down,
    }


def run_second_chance(
    soft_pairs: Iterable[Tuple[str, str]],
    gateway_url: str,
    api_key: Optional[str],
    timeout: float = 20.0,
    workers: int = 4,
    probe_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    delay_s: float = 0.0,
) -> Dict[Tuple[str, str], Dict[str, Any]]:
    """Probe soft-failed models once more after a short delay.

    Soft failures (timeout, 429, 5xx, unreachable) can be transient. A model
    that passes here returns to the healthy pool instead of the chain tail.
    """
    unique: Dict[Tuple[str, str], Tuple[str, str]] = {}
    for provider, model in soft_pairs:
        key = chain_policy.candidate_key(provider, model)
        unique.setdefault(key, (str(provider), str(model)))
    if not unique:
        return {}
    if delay_s and delay_s > 0:
        time.sleep(delay_s)

    def _one(item: Tuple[Tuple[str, str], Tuple[str, str]]):
        key, (provider, model) = item
        if probe_fn is not None:
            result = probe_fn(provider, model, gateway_url, api_key, timeout)
        else:
            result = probe_model(
                provider, model, gateway_url, api_key, timeout, retries=0
            )
        if not isinstance(result, dict):
            result = {"ok": bool(result)}
        result.setdefault("ok", False)
        result.setdefault("reason", "" if result.get("ok") else "unhealthy")
        result.setdefault("latency_ms", None)
        result.setdefault("reasoning", False)
        return key, result

    results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, min(int(workers), 16))
    ) as executor:
        for key, result in executor.map(_one, unique.items()):
            results[key] = result
    return results


def run_task_timings(
    ok_results: Dict[Tuple[str, str], Dict[str, Any]],
    gateway_url: str,
    api_key: Optional[str],
    timeout: float = 20.0,
    workers: int = 4,
    timing_probe_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[Tuple[str, str], Dict[str, Optional[float]]]:
    """Record short title and normal coding task latency for healthy models."""
    if not ok_results:
        return {}
    if timing_probe_fn is None and not api_key:
        return {}

    def _one(item: Tuple[Tuple[str, str], Dict[str, Any]]):
        key, health_result = item
        provider, model = key
        if timing_probe_fn is not None:
            result = timing_probe_fn(provider, model, gateway_url, api_key, timeout)
        else:
            result = probe_task_timing(provider, model, gateway_url, api_key, timeout)
        if not isinstance(result, dict):
            result = {"ok": bool(result)}
        title_ms = health_result.get("latency_ms")
        coding_ms = result.get("latency_ms") if result.get("ok") else None
        return key, {
            "title_ms": title_ms if isinstance(title_ms, (int, float)) else None,
            "coding_ms": coding_ms if isinstance(coding_ms, (int, float)) else None,
        }

    timings: Dict[Tuple[str, str], Dict[str, Optional[float]]] = {}
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=max(1, min(int(workers), 16))
    ) as executor:
        for key, row in executor.map(_one, ok_results.items()):
            timings[key] = row
    return timings


def load_task_timings_file(
    path: Optional[Path] = None,
) -> Dict[Tuple[str, str], Dict[str, Optional[float]]]:
    target = Path(path) if path else DEFAULT_TASK_TIMINGS_PATH
    if not target.exists():
        return {}
    try:
        data = json.loads(target.read_text())
    except (OSError, ValueError):
        return {}
    out: Dict[Tuple[str, str], Dict[str, Optional[float]]] = {}
    for raw_key, row in (data.get("models") or {}).items():
        if not isinstance(row, dict) or "/" not in str(raw_key):
            continue
        provider, model = str(raw_key).split("/", 1)
        out[(provider, model)] = {
            "title_ms": row.get("title_ms"),
            "coding_ms": row.get("coding_ms"),
        }
    return out


def write_task_timings_file(
    path: Optional[Path],
    timings: Dict[Tuple[str, str], Dict[str, Optional[float]]],
) -> None:
    target = Path(path) if path else DEFAULT_TASK_TIMINGS_PATH
    merged = load_task_timings_file(target)
    for key, row in timings.items():
        if row.get("title_ms") is None and row.get("coding_ms") is None:
            continue
        merged[key] = dict(merged.get(key) or {}, **row)
    payload = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "models": {
            f"{p}/{m}": row for (p, m), row in sorted(merged.items())
        },
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp.replace(target)


def _renumber_chain(chain: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    renumbered = []
    for idx, entry in enumerate(chain, start=1):
        copied = dict(entry)
        copied["priority"] = idx
        renumbered.append(copied)
    return renumbered


def _title_fast_sort_key(
    entry: Dict[str, Any],
    results: Dict[Tuple[str, str], Dict[str, Any]],
    tps_map: Dict[Tuple[str, str], float],
) -> Tuple:
    key = chain_policy.candidate_key(entry.get("provider"), entry.get("model"))
    result = results.get(key) or {}
    latency = result.get("latency_ms")
    tps = float(tps_map.get(key, 0) or 0)
    soft_rank = 1 if entry.get("last_resort") else 0
    reasoning_rank = 1 if result.get("reasoning") else 0
    if isinstance(latency, (int, float)):
        return (soft_rank, reasoning_rank, 0, float(latency), -tps, key)
    return (soft_rank, reasoning_rank, 1, float("inf"), -tps, key)


def _collect_raw_pairs(
    doc: Dict[str, Any], static_vms: Dict[str, Any]
) -> Tuple[List[Tuple[str, str]], Dict[str, Any]]:
    """Return unique raw (provider, model) pairs in non-static chains."""
    pairs: List[Tuple[str, str]] = []
    seen = set()
    for vm_name, cfg in (doc.get("virtual_models") or {}).items():
        if vm_name in static_vms or not isinstance(cfg, dict):
            continue
        for entry in cfg.get("fallback_chain") or []:
            if not isinstance(entry, dict):
                continue
            provider = entry.get("provider")
            model = entry.get("model")
            if not provider or not model:
                continue
            key = chain_policy.candidate_key(provider, model)
            if key not in seen:
                seen.add(key)
                pairs.append((str(provider), str(model)))
    return pairs, {}


def _compute_added_per_vm(
    live_doc: Dict[str, Any],
    merged_doc: Dict[str, Any],
    static_vms: Dict[str, Any],
) -> Dict[str, List[str]]:
    added_per_vm: Dict[str, List[str]] = {}
    live_vms = live_doc.get("virtual_models") or {}
    for vm_name, cfg in (merged_doc.get("virtual_models") or {}).items():
        if vm_name in static_vms or not isinstance(cfg, dict):
            continue
        before = {
            chain_policy.candidate_key(c.get("provider"), c.get("model"))
            for c in ((live_vms.get(vm_name) or {}).get("fallback_chain") or [])
            if isinstance(c, dict)
        }
        added = []
        for entry in cfg.get("fallback_chain") or []:
            if not isinstance(entry, dict):
                continue
            key = chain_policy.candidate_key(entry.get("provider"), entry.get("model"))
            if key not in before:
                added.append(f"{entry.get('provider')}/{entry.get('model')}")
        if added:
            added_per_vm[vm_name] = added
    return added_per_vm



def collect_probe_pairs(
    candidates: List[Dict[str, Any]],
    live_doc: Dict[str, Any],
    static_vms: Dict[str, Any],
    policy: Dict[str, Any],
    disabled_providers: Optional[Set[str]] = None,
) -> List[Tuple[str, str]]:
    """All provider/model pairs that could enter a generated chain."""
    pairs: List[Tuple[str, str]] = []
    seen = set()
    disabled = {str(p) for p in (disabled_providers or set())}

    def add(provider: Any, model: Any) -> None:
        if not provider or not model or str(provider) in disabled:
            return
        key = chain_policy.candidate_key(provider, model)
        if key in seen:
            return
        seen.add(key)
        pairs.append((str(provider), str(model)))

    for cand in candidates:
        add(cand.get("provider"), cand.get("model"))
    for vm_name, cfg in (live_doc.get("virtual_models") or {}).items():
        if vm_name in static_vms or not isinstance(cfg, dict):
            continue
        for entry in cfg.get("fallback_chain") or []:
            if isinstance(entry, dict):
                add(entry.get("provider"), entry.get("model"))
    for fallback in policy.get("direct_free_fallbacks") or []:
        if isinstance(fallback, dict):
            add(fallback.get("provider"), fallback.get("model"))
    return pairs


def regenerate(
    config_path: Path,
    providers_db_path: Path,
    policy_path: Optional[Path] = None,
    coding_rankings_path: Optional[Path] = None,
    chat_rankings_path: Optional[Path] = None,
    telemetry_db: Optional[str] = None,
    window_h: int = reorder_chains.DEFAULT_WINDOW_H,
    min_samples: int = reorder_chains.DEFAULT_MIN_SAMPLES,
    max_tps: float = reorder_chains.DEFAULT_MAX_TPS,
    max_ttft_ms: float = reorder_chains.DEFAULT_MAX_TTFT_MS,
    apply_changes: bool = False,
    health_check: bool = False,
    health_probe_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    gateway_url: Optional[str] = None,
    health_timeout: float = 20.0,
    health_workers: int = 4,
    router_config_path: Optional[Path] = None,
    cliproxy_models: Optional[List[str]] = None,
    task_timings_path: Optional[Path] = None,
    timing_probe_fn: Optional[Callable[..., Dict[str, Any]]] = None,
    second_chance: bool = True,
    second_chance_delay: float = 0.0,
) -> Tuple[int, Dict[str, Any]]:
    """Run one regeneration cycle. Returns (exit_code, report)."""
    config_path = Path(config_path)
    providers_db_path = Path(providers_db_path)
    if not config_path.exists():
        logger.error("config not found: %s", config_path)
        return 1, {"error": f"config not found: {config_path}"}
    if not providers_db_path.exists():
        logger.error("providers_database not found: %s", providers_db_path)
        return 1, {"error": f"providers_database not found: {providers_db_path}"}

    policy = chain_policy.load_policy(policy_path)
    router_cfg = Path(router_config_path) if router_config_path else DEFAULT_ROUTER_CONFIG
    disabled_providers = load_disabled_providers(router_cfg)
    db_candidates = load_db_candidates(
        providers_db_path, disabled_providers=disabled_providers
    )
    cliproxy_candidates = load_cliproxyapi_candidates(router_cfg, cliproxy_models)
    candidates = _merge_candidates(db_candidates, cliproxy_candidates)
    live_doc = yaml.safe_load(config_path.read_text()) or {}
    static_vms = reorder_chains.load_static_virtual_models(
        reorder_chains.STATIC_VIRTUAL_MODELS_PATH
    )

    health_report: Dict[str, Any] = {
        "enabled": bool(health_check),
        "available": False,
        "checked": 0,
        "excluded": [],
        "soft_failed": [],
        "second_chance_checked": 0,
        "second_chance_recovered": [],
        "reason": "",
        "order_changed": [],
        "timings_measured": 0,
    }
    health_results: Dict[Tuple[str, str], Dict[str, Any]] = {}
    health_available = False
    health_skip_reason = ""
    build_policy = policy
    excluded_keys: Set[Tuple[str, str]] = set()
    soft_keys: Set[Tuple[str, str]] = set()
    proxy_key = None
    url = gateway_url or os.environ.get("GATEWAY_URL", "http://127.0.0.1:8000")
    task_timings: Dict[Tuple[str, str], Dict[str, Optional[float]]] = {}

    if health_check:
        raw_pairs = collect_probe_pairs(
            candidates,
            live_doc,
            static_vms,
            policy,
            disabled_providers=disabled_providers,
        )
        if health_probe_fn is None:
            proxy_key = load_proxy_api_key()
        health = run_health_check(
            raw_pairs,
            url,
            proxy_key,
            timeout=health_timeout,
            workers=health_workers,
            probe_fn=health_probe_fn,
        )
        health_report["available"] = bool(health.get("available"))
        health_report["reason"] = health.get("reason", "")
        health_results = health.get("results") or {}
        health_report["checked"] = len(health_results)
        health_available = bool(health.get("available"))
        if not health_available:
            health_skip_reason = health.get("reason") or "unavailable"
        else:
            provider_down = health.get("provider_down") or set()
            excluded_map: Dict[Tuple[str, str], str] = {}
            soft_map: Dict[Tuple[str, str], str] = {}
            for key, result in health_results.items():
                if result.get("ok"):
                    continue
                reason = str(result.get("reason") or "unhealthy")
                if key[0] in provider_down:
                    excluded_map[key] = f"provider down: {reason}"
                elif is_soft_failure(reason):
                    soft_map[key] = reason
                else:
                    excluded_map[key] = reason
            if second_chance and soft_map:
                soft_pairs = [
                    (p, m)
                    for (p, m) in raw_pairs
                    if chain_policy.candidate_key(p, m) in soft_map
                ]
                recovered_map = run_second_chance(
                    soft_pairs,
                    url,
                    proxy_key,
                    timeout=health_timeout,
                    workers=health_workers,
                    probe_fn=health_probe_fn,
                    delay_s=second_chance_delay,
                )
                health_report["second_chance_checked"] = len(recovered_map)
                for key, result in recovered_map.items():
                    if not result.get("ok"):
                        continue
                    previous = soft_map.pop(key, "")
                    health_results[key] = result
                    health_report["second_chance_recovered"].append(
                        {
                            "provider": key[0],
                            "model": key[1],
                            "previous_reason": previous,
                        }
                    )
            excluded_keys = set(excluded_map)
            soft_keys = set(soft_map)
            healthy_direct = [
                fb
                for fb in (policy.get("direct_free_fallbacks") or [])
                if chain_policy.candidate_key(fb.get("provider"), fb.get("model"))
                not in excluded_map
            ]
            if not healthy_direct:
                for cand in candidates:
                    key = chain_policy.candidate_key(
                        cand.get("provider"), cand.get("model")
                    )
                    if key not in excluded_map:
                        healthy_direct = [
                            {
                                "provider": cand["provider"],
                                "model": cand["model"],
                            }
                        ]
                        break
            if healthy_direct:
                build_policy = copy.deepcopy(policy)
                build_policy["direct_free_fallbacks"] = healthy_direct
            health_report["excluded"] = [
                {"provider": p, "model": m, "reason": r}
                for (p, m), r in sorted(excluded_map.items())
            ]
            health_report["soft_failed"] = [
                {"provider": p, "model": m, "reason": r}
                for (p, m), r in sorted(soft_map.items())
            ]
            ok_results = {
                key: result
                for key, result in health_results.items()
                if result.get("ok")
            }
            if ok_results and (
                timing_probe_fn is not None or (health_probe_fn is None and proxy_key)
            ):
                task_timings = run_task_timings(
                    ok_results,
                    url,
                    proxy_key,
                    timeout=health_timeout,
                    workers=health_workers,
                    timing_probe_fn=timing_probe_fn,
                )
                health_report["timings_measured"] = len(task_timings)
                if apply_changes and task_timings:
                    write_task_timings_file(task_timings_path, task_timings)

    if health_check and not health_available:
        log_lines = [
            f"health check unavailable: {health_skip_reason}; refusing to write unfiltered chains"
        ]
        report = {
            "added": {},
            "candidates_total": len(candidates),
            "log": log_lines,
            "wrote": False,
            "health": health_report,
        }
        return 3, report

    merged_doc, added_per_vm, log_lines = build_merged_doc(
        live_doc,
        candidates,
        coding_rankings_path,
        chat_rankings_path,
        build_policy,
        exclude_keys=excluded_keys,
        disabled_providers=disabled_providers,
        soft_keys=soft_keys,
    )
    if health_check:
        if health_available:
            for entry in health_report["excluded"]:
                log_lines.append(
                    f"[health] exclude {entry['provider']}/{entry['model']} "
                    f"({entry['reason']})"
                )
            for entry in health_report.get("second_chance_recovered", []):
                log_lines.append(
                    f"[health] second chance recovered "
                    f"{entry['provider']}/{entry['model']} "
                    f"(was {entry['previous_reason']})"
                )
            for entry in health_report["soft_failed"]:
                log_lines.append(
                    f"[health] soft tail {entry['provider']}/{entry['model']} "
                    f"({entry['reason']})"
                )
            log_lines.append(
                "health check probed %d model(s), excluded %d hard failure(s), "
                "kept %d soft failure(s) at chain tail"
                % (
                    health_report["checked"],
                    len(health_report["excluded"]),
                    len(health_report["soft_failed"]),
                )
            )

    health_changed = False
    if health_available and health_results:
        tps_map = {
            chain_policy.candidate_key(c.get("provider"), c.get("model")): float(
                c.get("tps", 0) or 0
            )
            for c in candidates
        }
        for vm_name, cfg in (merged_doc.get("virtual_models") or {}).items():
            if vm_name in static_vms or not isinstance(cfg, dict):
                continue
            chain = [
                e for e in (cfg.get("fallback_chain") or []) if isinstance(e, dict)
            ]
            before_order = [(e.get("provider"), e.get("model")) for e in chain]
            live_before = [
                (e.get("provider"), e.get("model"), bool(e.get("last_resort")))
                for e in (
                    ((live_doc.get("virtual_models") or {}).get(vm_name) or {}).get(
                        "fallback_chain"
                    )
                    or []
                )
                if isinstance(e, dict)
            ]
            for entry in chain:
                key = chain_policy.candidate_key(
                    entry.get("provider"), entry.get("model")
                )
                if key in soft_keys:
                    entry["last_resort"] = True
                else:
                    entry.pop("last_resort", None)
            if vm_name == "title-fast":
                # Reasoning models can return empty visible text on short title
                # prompts; keep them out when non-reasoning models exist.
                non_reasoning = [
                    e
                    for e in chain
                    if not (
                        health_results.get(
                            chain_policy.candidate_key(
                                e.get("provider"), e.get("model")
                            )
                        )
                        or {}
                    ).get("reasoning")
                ]
                if non_reasoning:
                    chain = non_reasoning
                kept = sorted(
                    chain,
                    key=lambda e: _title_fast_sort_key(e, health_results, tps_map),
                )[:15]
                after_order = [(e.get("provider"), e.get("model")) for e in kept]
                if after_order != before_order:
                    health_report["order_changed"].append(vm_name)
                log_lines.append(
                    f"[{vm_name}] fastest-first: "
                    + ", ".join(f"{p}/{m}" for p, m in after_order[:5])
                    + ("..." if len(after_order) > 5 else "")
                )
                cfg["fallback_chain"] = _renumber_chain(kept)
            else:
                cfg["fallback_chain"] = _renumber_chain(chain)
            after_state = [
                (e.get("provider"), e.get("model"), bool(e.get("last_resort")))
                for e in cfg["fallback_chain"]
            ]
            if after_state != live_before:
                health_changed = True

    added_per_vm = _compute_added_per_vm(live_doc, merged_doc, static_vms)
    added_total = sum(len(v) for v in added_per_vm.values())

    metadata = merged_doc.setdefault("metadata", {})
    metadata["last_regenerate_at"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    metadata["last_regenerate_stats"] = {
        "db_candidates": len(db_candidates),
        "cliproxy_candidates": len(cliproxy_candidates),
        "candidates_added": added_total,
        "vms_updated": len(added_per_vm),
        "health_checked": health_report["checked"],
        "health_excluded": len(health_report["excluded"]),
        "health_soft_failed": len(health_report["soft_failed"]),
        "health_second_chance_recovered": len(
            health_report.get("second_chance_recovered", [])
        ),
        "timings_measured": health_report["timings_measured"],
    }

    report: Dict[str, Any] = {
        "added": added_per_vm,
        "candidates_total": len(candidates),
        "log": log_lines,
        "wrote": False,
        "health": health_report,
    }
    with tempfile.TemporaryDirectory(prefix="regen-chains-") as tmp:
        staging = Path(tmp) / "virtual_models.staging.yaml"
        chain_policy.write_yaml_atomic(staging, merged_doc, allow_unicode=True)
        total, reordered, reorder_log = reorder_chains.reorder_config(
            config_path=staging,
            telemetry_db=telemetry_db or reorder_chains.DEFAULT_TELEMETRY_DB,
            window_h=window_h,
            min_samples=min_samples,
            max_tps=max_tps,
            max_ttft_ms=max_ttft_ms,
            dry_run=False,
            task_timings=task_timings,
        )
        report["total_models"] = total
        report["reordered"] = reordered
        report["log"] = log_lines + reorder_log

        if apply_changes:
            ts = time.strftime("%Y%m%dT%H%M%S", time.gmtime())
            backup_path = config_path.with_name(f"{config_path.name}.bak-pre-regen-{ts}")
            shutil.copy2(config_path, backup_path)
            reorder_chains.prune_backups(config_path)
            shutil.copy2(staging, config_path)
            report["wrote"] = True
            report["log"].append(f"WROTE {config_path} (backup: {backup_path.name})")
        else:
            report["log"].append(f"DRY RUN - would write {config_path}")

    if added_total == 0 and reordered == 0 and not health_changed:
        return 2, report
    return 0, report


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Regenerate + reorder virtual model chains from providers_database.yaml"
    )
    parser.add_argument(
        "--config", type=Path, default=DEFAULT_CONFIG_PATH,
        help=f"Path to virtual_models.yaml (default: {DEFAULT_CONFIG_PATH})",
    )
    parser.add_argument(
        "--providers-db", type=Path, default=DEFAULT_PROVIDERS_DB,
        help=f"Path to providers_database.yaml (default: {DEFAULT_PROVIDERS_DB})",
    )
    parser.add_argument(
        "--policy", type=Path, default=DEFAULT_POLICY_PATH,
        help=f"Path to fallback-chain exclusion policy (default: {DEFAULT_POLICY_PATH})",
    )
    parser.add_argument(
        "--coding-rankings", type=Path, default=None,
        help="Path to model_rankings.yaml (default: config/model_rankings.yaml)",
    )
    parser.add_argument(
        "--chat-rankings", type=Path, default=None,
        help="Path to chat_model_rankings.yaml (default: config/chat_model_rankings.yaml)",
    )
    parser.add_argument(
        "--telemetry-db", default=None,
        help=(
            "Path to telemetry SQLite "
            f"(default: TELEMETRY_DB_PATH env or {reorder_chains.DEFAULT_TELEMETRY_DB})"
        ),
    )
    parser.add_argument("--window-h", type=int, default=reorder_chains.DEFAULT_WINDOW_H)
    parser.add_argument("--min-samples", type=int, default=reorder_chains.DEFAULT_MIN_SAMPLES)
    parser.add_argument("--max-tps", type=float, default=reorder_chains.DEFAULT_MAX_TPS)
    parser.add_argument("--max-ttft-ms", type=float, default=reorder_chains.DEFAULT_MAX_TTFT_MS)
    parser.add_argument(
        "--apply", action="store_true",
        help="Write the regenerated config (default: dry-run, no writes)",
    )
    parser.add_argument(
        "--no-health-check", action="store_true",
        help="Skip the live per-model health/credit probe (default: probe through local gateway)",
    )
    parser.add_argument(
        "--gateway-url", default=None,
        help="Local gateway base URL for health probes (default: GATEWAY_URL or http://127.0.0.1:8000)",
    )
    parser.add_argument(
        "--router-config", type=Path, default=DEFAULT_ROUTER_CONFIG,
        help=f"Path to router_config.yaml for disabled providers and cliproxyapi URL (default: {DEFAULT_ROUTER_CONFIG})",
    )
    parser.add_argument(
        "--task-timings", type=Path, default=DEFAULT_TASK_TIMINGS_PATH,
        help=f"Path to write measured title/coding task timings (default: {DEFAULT_TASK_TIMINGS_PATH})",
    )
    parser.add_argument(
        "--health-timeout", type=float, default=20.0,
        help="Timeout in seconds for each model health probe (default: 20)",
    )
    parser.add_argument(
        "--health-workers", type=int, default=4,
        help="Concurrent model health probes (default: 4)",
    )
    parser.add_argument(
        "--second-chance-delay", type=float, default=3.0,
        help="Seconds to wait before one extra probe of soft-failed models (default: 3)",
    )
    parser.add_argument(
        "--no-second-chance", action="store_true",
        help="Skip the second-chance probe for soft-failed models",
    )
    parser.add_argument("--verbose", "-v", action="store_true", help="Debug logging")
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )

    try:
        code, report = regenerate(
            config_path=args.config,
            providers_db_path=args.providers_db,
            policy_path=args.policy,
            coding_rankings_path=args.coding_rankings,
            chat_rankings_path=args.chat_rankings,
            telemetry_db=args.telemetry_db,
            window_h=args.window_h,
            min_samples=args.min_samples,
            max_tps=args.max_tps,
            max_ttft_ms=args.max_ttft_ms,
            apply_changes=args.apply,
            health_check=not args.no_health_check,
            gateway_url=args.gateway_url,
            health_timeout=args.health_timeout,
            health_workers=args.health_workers,
            router_config_path=args.router_config,
            task_timings_path=args.task_timings,
            second_chance=not args.no_second_chance,
            second_chance_delay=args.second_chance_delay,
        )
    except Exception as exc:  # surface as exit code, not traceback
        logger.error("regeneration failed: %r", exc)
        return 1

    for line in report.get("log", []):
        print(line)
    added = sum(len(v) for v in report.get("added", {}).values())
    logger.info(
        "done: %d candidates added across %d VMs, %d/%d models reordered (wrote=%s)",
        added,
        len(report.get("added", {})),
        report.get("reordered", 0),
        report.get("total_models", 0),
        report.get("wrote", False),
    )
    return code


if __name__ == "__main__":
    sys.exit(main())
