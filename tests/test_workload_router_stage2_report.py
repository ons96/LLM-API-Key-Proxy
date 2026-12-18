"""Tests for the Stage 2 shadow report tool (#1090)."""

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
TOOL = REPO / "tools" / "workload_router_stage2_report.py"


def _load_tool():
    spec = importlib.util.spec_from_file_location("workload_router_stage2_report", TOOL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_jsonl(path, rows):
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n")


def _chains(tmp_path):
    path = tmp_path / "virtual_models.yaml"
    path.write_text("virtual_models:\n  coding-fast: {}\n  coding-smart: {}\n")
    return path


def test_direct_model_calls_stay_out_of_agreement_ratio(tmp_path, capsys):
    tool = _load_tool()
    log = tmp_path / "log.jsonl"
    _write_jsonl(
        log,
        [
            {"live_model": "coding-fast", "tier": "fast_general", "why": "chain_top", "phase": ""},
            {"live_model": "coding-fast", "tier": "code_debug", "why": "chain_top", "phase": ""},
            {"live_model": "nvidia/moonshotai/kimi-k3.1-pro", "tier": "fast_general", "why": "chain_top", "phase": ""},
            {"live_model": "coding-smart", "tier": "fast_tool", "why": "chain_top", "phase": ""},
            {"live_model": "glm5-elite", "tier": "fast_general", "why": "chain_top", "phase": ""},
        ],
    )

    rc = tool.main([str(log), "--chains", str(_chains(tmp_path))])
    out = capsys.readouterr().out

    assert rc == 0
    assert "agreement: 1/2 (50.0%)" in out
    assert "direct provider/model requests (no alias intent): 1" in out
    assert "other virtual-model aliases (no declared intent): 1" in out
    assert "unknown model names: 1" in out
    assert "coding-fast (2): fast_general 1, code_debug 1" in out


def test_empty_log_exits_nonzero(tmp_path, capsys):
    tool = _load_tool()
    log = tmp_path / "log.jsonl"
    log.write_text("")

    rc = tool.main([str(log), "--chains", str(_chains(tmp_path))])

    assert rc == 1
    assert "empty" in capsys.readouterr().out


def test_missing_chains_file_still_reports(tmp_path, capsys):
    tool = _load_tool()
    log = tmp_path / "log.jsonl"
    _write_jsonl(
        log,
        [
            {"live_model": "coding-fast", "tier": "fast_general", "why": "chain_top", "phase": ""},
            {"live_model": "direct/model", "tier": "fast_general", "why": "chain_top", "phase": ""},
        ],
    )

    rc = tool.main([str(log), "--chains", str(tmp_path / "missing.yaml")])
    out = capsys.readouterr().out

    assert rc == 0
    assert "agreement: 1/1 (100.0%)" in out
    assert "direct provider/model requests (no alias intent): 1" in out
