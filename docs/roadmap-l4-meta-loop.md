# L4/L4.5 Self-Optimizing Router - Roadmap

Extends the existing `llm-api-key-proxy` gateway with a closed self-optimization
loop. Objective: minimize cost/latency subject to a hard quality floor, by
letting a nightly job rewrite **configuration only**.

## What already exists (do not rebuild)

| Capability | Location | Status |
|---|---|---|
| FastAPI gateway + RouterCore | `src/proxy_app/main.py`, `router_core.py` | working |
| 33 provider adapters | `rotator_library/providers/` | working |
| Fallback chains (virtual models) | `config/virtual_models.yaml` | working |
| Telemetry (TTFT/TPS/total_ms) | `src/proxy_app/telemetry/logger.py` -> SQLite | working |
| Telemetry-driven chain reorder | `scripts/reorder_chains.py` + `.timer` (30 min) | working, canary-gated (#1424) |
| Scoring weights (U-formula) | `config/scoring_config.yaml` | working |
| Cooldown policy (wait vs fallback) | `config/cooldown_policy.yaml` | working |
| Dead-provider fast-skip | `config/dead_providers.yaml` | working |
| Intent classification | `src/proxy_app/intent_detector.py` | working |
| Semantic auto-router | `src/proxy_app/semantic_router.py` | default-off |
| Request features / tier / latency predict | `src/proxy_app/routing/` | working |
| Benchmark ranking | `model_ranker.py` + `config/model_rankings.yaml` | working |
| Config change -> smart restart | `src/proxy_app/config_watcher.py` | working |
| Tests | `tests/test_router_core.py` (pytest) | working |

## The actual gap

1. **No verification gate.** `reorder_chains.py` mutates `virtual_models.yaml`
   with a `.bak` and trusts its own score. Nothing replays a golden dataset
   before the change goes live.
2. **Cost objective: partly closed.** The scorecard now prices every
   provider/model from `config/model_prices.yaml` (`telemetry/costs.py`) and a
   priced model's score is divided by `1 + usd_per_mtok`, so spend influences
   chain order; free and unpriced models score exactly as before. Still
   missing: per-request `cost_usd` in the telemetry schema, and a hard ceiling
   in USD (#1424's ceiling is still denominated in `C_opp`).
3. **Loop is VPS-local.** It runs from a 30-min systemd timer on a 954 MB box
   and cannot run the test suite or call a reasoning model to propose policy.
4. **Optimization surface is one file.** Only chain priority is tunable; the
   provider enable/disable, cooldown, and routing-table levers are untouched.
5. **No immutable boundary.** Nothing mechanically prevents a future loop from
   editing evaluator code or tests.

## Phases

### M1 - MVP Gateway (deterministic)
- `config/routing_policy.yaml`: category -> ordered target list, the ONE file
  the loop is allowed to rewrite in v1.
- Loader + hook so a request is classified (reuse `routing/request_features.py`
  + `intent_detector.py`) and dispatched per policy.
- Emit a routing-decision log row (category, chosen target, reason).
- Acceptance: one local request routes to the configured target; log row exists.

### M2 - Telemetry & evaluation
- Extend SQLite schema: `prompt_category`, `route_target`, `cost_usd`,
  `success`, `judge_score`.
- Price table (`config/model_prices.yaml`) -> cost from token counts.
- Golden dataset `tests/fixtures/golden_routing.jsonl` + offline replay harness
  producing a scorecard (quality, cost, p50/p95 latency, fallback rate).
- Acceptance: replay produces a stable scorecard on a frozen fixture.

Status: mostly landed. `prompt_category`/`policy_target`/`resolved_target`/
`decision_reason` exist with an idempotent migration (#1414); `cost_usd` is
nullable so unpriced != free (#432); the scorecard now carries cost, unit
price, p50/p95 and fallback rate; `scripts/replay_policy.py` scores the golden
corpus. `judge_score` is still absent: there is no judge producing it.

Scoring rule used by `scripts/replay_policy.py` (call it the objective):
- A route is **correct** when the target a policy names for a category is
  reachable in `config/virtual_models.yaml` and its model satisfies the entry's
  `requires` capability. Unreachable or phantom targets are errors.
- The **quality floor** is the verifier's `scripts/quality_floor.py` stage, not
  the classifier: routing may move only within chains that floor accepts.
- Classifier agreement (labelled class vs predicted class) is reported and
  gated at a ratchet floor that may only be raised; it is currently the weakest
  link (see the disagreements list in the replay output).

### M3 - Meta-loop (GitHub Actions)
- Nightly workflow (free public runner; no local inference):
  1. aggregate telemetry -> scorecard
  2. call a free cloud model (Groq / Gemini / OpenRouter free tier) with a
     strict JSON-schema prompt -> candidate `routing_policy.yaml`
  3. run immutable verifier (pytest + golden replay)
  4. commit-if-pass, else open a proposal PR/issue.
- Acceptance: workflow runs green on a no-op proposal; a deliberately bad
  proposal is rejected and opened as a PR instead of committed.

### M4 - Safety & refinement
- Immutable verifier suite + `CODEOWNERS`.
- CI guard: meta-loop diff MUST touch only `config/**`; touching
  `src/proxy_app/telemetry/`, `tests/`, or the verifier fails the job.
- Rollback (timestamped `.bak`), canary, and a hard cost ceiling.
- Acceptance: a diff touching `tests/` is rejected by CI.

Status (2026-12-02):

| Lever | Entry point | Enforced by |
|---|---|---|
| One-command rollback | `scripts/rollback_config.py [--list] [--dry-run]` | restore is atomic and byte-for-byte (`tests/test_loop_safety.py`) |
| Canary + auto-revert | `scripts/reorder_chains.py --canary-state ... --check-canary` | window recorded after every rewrite; next tick reverts on a fallback/error-rate regression |
| Cost ceiling (USD) | `scripts/meta_loop.py ceiling` | candidate above `cost_ceiling.max_usd_per_mtok` is rejected before `verify` |

`config/loop_policy.yaml` holds the window, thresholds and cap. The ceiling is
a unit price (USD per blended million tokens from `config/model_prices.yaml`),
not C_opp: C_opp stays a U-formula scoring input and prunes nothing. An
unpriced target is reported and counted, never treated as free.

## Hard constraints

- Free tier only. No paid API, no local LLM inference for the loop.
- The loop NEVER edits source or tests - config YAML only.
- Metadata-only telemetry: no prompt bodies, no secrets.
- Must run inside the 1 GB / 0.1 vCPU budget; no new heavy runtime.

## Prior art / related

- #949 prompt-classifier routing (blocked, human rollout)
- #843 agentic efficiency program (closed)
- #482 smart-routing gateway EPIC (closed)
- #1122 wire benchmark scores into chain ordering (closed)
- #813 dead-provider fast-skip (closed)
