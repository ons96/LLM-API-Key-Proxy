# Handoff for Freebuff / next harness — LLM-API-Key-Proxy status & next work

Date: 2026-12-14
Repo: `ons96/LLM-API-Key-Proxy` (local: `/root/.buddy/work/gateway-decision/LLM-API-Key-Proxy`)
Related repo: `ons96/llm-gateway` (config/inventory only, last commit 2026-11-07)

## Copy-paste prompt for the next harness

```text
Read HANDOFF-FREEBUFF-2026-12-14.md in the repo root first, plus
docs/ARCHITECTURE-DECISION-2026-11-22.md, SPEC.md, and
workload-router/STATE.md (last entries). Work in LLM-API-Key-Proxy.
Follow the ordered work plan in that handoff. Do NOT merge
s0-cost-vector to main, deploy, cut over traffic, change
RetryTimes/stream overrides on the VPS, or guess the owner
decisions listed as blocking — those need explicit owner approval.
Start with step 1 (verify current state) and update STATE.md / this
handoff after each verified milestone. Run tests from the correct
directories (see Verification below) and report real results only.
```

## TL;DR

A lot is built and locally proven, but almost nothing new serves
production traffic yet. The legacy LiteLLM gateway on `:8000` is the
live rollback path. The new architecture (New-API transport on
`:8001` + `workload-router/` Python sidecar as router brain, LiteLLM
frozen as rollback) was decided 2026-11-22 but is blocked on:
(1) an unmerged 80-commit branch `s0-cost-vector`, (2) 6 open
routing-correctness issues, (3) a `router/tools` alias collision,
and (4) several owner-only decisions. Momentum feels stalled
because proof exists mostly on a laptop/disposable namespace, not
yet as a VPS canary serving real clients.

Key state at audit time (2026-12-14, local repo):

- `main`: `2a2a39b` (2026-11-20)
- `origin/s0-cost-vector`: `2383c6c` (2026-11-17), 80 ahead / 7 behind `main`,
  ~20,121 insertions across 83 files vs `main`
- Decision doc branch (this checkout): `docs/architecture-decision-2026-11-22`,
  tip `f0d8e84` (2026-11-22) — the decision doc itself is NOT yet on `main`
- `workload-router/` tests: **403 passed** when run from inside
  `workload-router/` on 2026-12-14 (see Verification — running from
  repo root fails collection, that is a known path issue, not a break)

## What is working (verified, with evidence limits)

### Legacy LiteLLM gateway (`:8000`, rollback path, still production)

Per `SPEC.md` (canonical, consolidated 2026-07-10) and `AGENTS.md`:

- FastAPI OpenAI-compatible gateway: `/v1/chat/completions`,
  `/v1/responses`, `/v1/embeddings`, `/v1/models`, `/v1/tps-stats`,
  `/v1/token-count`, `/v1/cost-estimate`
- 33 providers, 17 virtual models (`coding-elite/smart/fast`,
  `chat-elite/smart/fast/rp`, `auto`/`router/auto`, `glm5-elite`,
  `agent-*` variants)
- Semantic `auto` routing, 80/15/5 scoring (agentic/TPS/availability)
  with SWE-bench floors: elite ≥70, smart ≥65; free-model baseline
  exclusion (floor 30.0)
- Telemetry: passive LiteLLM callback (`/dev/shm/telemetry.db`,
  real TTFT/TPS) + active rotator telemetry
  (`/tmp/llm_proxy_telemetry.db`, 30-min VPS probe cron)
- Health checker, penalty store, cooldown policy (wait-vs-switch),
  distributed cooldown + per-(provider,model) concurrency gate,
  dynamic chain re-ranker (opt-in, `USE_DYNAMIC_CHAIN`)
- systemd-managed on VPS-40 (`llm-gateway.service`, MemoryMax ~400M),
  NOT PM2/nohup. Repo `AGENTS.md:209-214` has the gotchas.

Caveat: checked-in `config/virtual_models.yaml` is NOT byte-identical
to live VPS state (VPS regenerates/reorders on cron). Do not treat
the local YAML chain order as production truth.

### New-API sidecar (`workload-router/`, the new router brain)

Most complete new piece. Verified 2026-12-14 locally:

- `cd workload-router && python3 -m pytest tests -q` → **403 passed**
- Components: `quota_ledger.py`, `route_policy.py`,
  `newapi_runtime.py`, `newapi_server.py` (loopback entrypoint),
  `newapi_catalog.py`, `newapi_operator.py`, `newapi_benchmark.py`
- Invariants: reserve-before-attempt, settle-on-finish, cancel only
  unstarted leases, unknown/truncated usage keeps full charge,
  learned limits only tighten, `RetryTimes=0`, one private alias per
  provider/model/key, strict boot audit, free-only fail-closed
- ~26 MB RSS measured (fits 1 GB VPS; keep it that way, stdlib only)

Live-proven locally/disposable namespace (2026-11-04/05, see
`HANDOFF-CURRENT-newapi-sidecar.md` + `workload-router/STATE.md`):

- Real OpenRouter (`cohere/north-mini-code:free`) chat/SSE + real
  OpenCode read loop; real Mistral `codestral-latest` chat/SSE
- Controlled pre-output failover Mistral→OpenRouter and back
  (injected local 429; different models in one profile — NOT
  same-model canonical parity, NOT spontaneous upstream-429 proof)
- Deterministic 5-case coding/tool workload: 5/5 correct at
  512-token cap with bounded per-minute wait (one route, one batch)
- All 19 legacy aliases return 200 through the real entrypoint;
  unauthenticated `/health` liveness alias; restart preserves
  quota/cooldown state
- Groq `openai/gpt-oss-20b` generation returned 403 live — not
  retried/rotated. Do not hammer it to force a pass.

This is local evidence only. It is NOT VPS canary, sustained-load,
or production proof.

### New-API v1 prototype (native routing, no sidecar)

Proven 2026-11-03 (`workload-router/docs/newapi-v1-v2-roadmap.md`):
direct `agnes-3.0-flash` cross-provider failover both directions
(KiosAPI ↔ CrowLLM) with valid tool calls and one OpenCode tool
loop. `router/fast`/`router/balanced` are Groq-only in practice and
are NOT fallback routes. v1 is a prototype namespace, not a
smaller gateway; legacy aliases intentionally absent.

### Routing review fixes already landed (do not redo)

Closed since the 2026-11-22 decision wrote `issue.md` — that
checklist is partly stale. Closed: #370 (no cross-upstream fallback
after streamed output), #371 (terminal stream failures ≠ success),
#372 (forward explicit `max_tokens`), #373 (return truncated
responses), #377 (persist counters), #378 (transient 429 vs finite
credits), #379, #381, #382, #383, #386, #387. Always re-check
GitHub issue state instead of trusting `issue.md` checkboxes.

## What is outstanding

### P0 — blockers to any cutover

1. **Merge `s0-cost-vector` (OWNER APPROVAL REQUIRED).**
   80 commits ahead: cost vector, live ladder, token refresh,
   recovery timer, durable admin token minted + proven on canary
   `:8124`, proven reboot. `main` carries the deploy trigger, so
   merging is an owner decision, not an agent step. Also 7 behind
   `main` — rebase/review needed. Gate: demo canaries on the branch
   revision, `main` tests green.
2. **Merge the decision doc itself.** `docs/ARCHITECTURE-DECISION-2026-11-22.md`
   + `issue.md` work order currently sit on an unmerged branch.
   Nothing downstream is binding until this lands.
3. **`router/tools` alias collision.** Published by New-API channels
   3, 13, 14, 26, 27. Strict audit requires exactly one canonical
   channel per alias. Picking the canonical channel per alias is an
   operator decision; then `groq-tools` should pass strict audit.
4. **VPS state is stale.** Last recorded inventory is 2026-11-03/05:
   New-API `v1.0.0-rc.36` on `:8001` with `RetryTimes=3`, forced
   `param_override={"stream":true}` on channels 3/4, no 2FA
   enrollments, legacy gateway on `:8000`. Nobody has freshly
   verified VPS-40 since. A read-only inventory refresh is required
   before planning any canary (do not change config yet).
5. **Sidecar has never served on VPS-40.** No VPS strict
   config/proof provisioning, no resource/load measurement on the
   real host, no rollback drill on the real host. Local 402→403-test
   passes do not close this.

### P1 — open correctness issues (GitHub, `ons96/LLM-API-Key-Proxy`)

Re-check live state before starting; snapshot 2026-12-14, all open:

- #374 `fix(quota)`: reserve each physical upstream retry
- #375 `fix(quota)`: reserve and settle streamed token usage
- #376 `fix(quota)`: load production provider limits/credit metadata
- #380 `fix(router)`: count tools, tool arguments, output in context admission
- #384 `fix(retry)`: publish cooldown before waiting, bound retries
- #385 `fix(retry)`: align whole-chain streaming retry semantics
- #369 umbrella: independently verify routing response-integrity/quota findings

Also still open: #265 (routing engine correctness test suite),
#264 (push pending provider additions). Ignore unless asked: swarm
smoke tests #256/#257/#259 and old Kilo phase issues (#17–#133) —
noise, do not chase.

### P1 — parity gaps (sidecar vs legacy surface)

- 28 sidecar paths vs 30 legacy paths; 5 absent/partial. Remaining
  exceptions needing per-consumer decisions: `/v1/responses` and
  embeddings callers, process-local model sessions, stale provider
  status, CLIProxyAPI. See `workload-router/docs/gateway-compatibility.md`.
  Do not add empty shims or claim parity from a 200 response.
- Deterministic keyword `auto` classification ≠ legacy semantic
  router parity. Full phase inference and live chain equivalence open.
- No same-model canonical parity proven yet (see Mistral/OpenRouter note).
- Post-output stream failure with real providers, quotas under load:
  open gates.

### P2 — learning layer (only AFTER cutover, in this order)

Per architecture decision step 7: S2 grading plugin (OpenCode client
oracle — today's missing piece) → S3 ladder → S4 shadow prices →
S8 priors. Tier-2 embeddings only if graded data shows tier-1
classification is the bottleneck. Current benchmark grades are
synthetic/scripted, not real LLM quality grades.

### P2 — stale/never-built items from `SPEC.md` Open Gaps

Still `new` unless re-verified: #339 Model Council (MoA/best-of-N),
#331 category leaderboard endpoints, #330 Bradley-Terry vs Bayesian
shrinkage, #329 data-driven weight optimization, #334 shared alias
map, #333 consolidate dup leaderboard repos, #338 leaderboard
fetcher, #257 cross-ref free providers, #256 tool scout, #19/#20
chatbot-with-search / research tool, #290 free-type taxonomy
(partial). Event-driven recalculation endpoint
(`/v1/admin/recalculate-rankings`) and 6-hour provider model-list
refresh were planned but never built.

## Owner decisions still needed (do NOT guess these)

From `docs/ARCHITECTURE-DECISION-2026-11-22.md` and
`llm-gateway/QUESTIONS.md`:

1. Approve merging `s0-cost-vector` into `main` (deploy trigger).
2. Approve eventual default cutover + rollback window.
3. `lambda_T` — value of one hour of owner time; without it cost
   vs latency cannot be compared. Needed before S4 shadow prices.
4. Which benchmark sources may seed priors; whether paid routes
   stay visible in reports while `free_only` is on.
5. Four held model additions: Groq `qwen/qwen3.8-27b` + four
   OpenRouter `:free` ids (unverified against relay). The three
   safety/classification models (prompt-guard x2, gpt-oss-safeguard)
   should stay OUT of chat channels.
6. Canonical channel per colliding alias (esp. `router/tools`).
7. Legal review of offering the gateway to others (task-board #516).
8. Sidecar distribution license: New-API is AGPL-3.0; sidecar
   license unresolved — do not relabel MIT.

`llm-gateway/QUESTIONS.md` items 1 (ch11 repoint, resolved
2026-11-06) and 4 (host-overload guard upstream bug, health check
already skips) need no action unless owner reopens them.

## Ordered next moves (follow in sequence; gate each)

1. **Verify, don't assume.** `git fetch`, compare `main` vs
   `origin/s0-cost-vector` vs decision branch, re-check open issues
   #369/#374–#376/#380/#384/#385 live, run both test suites correctly
   (below). Update this handoff if anything differs.
2. **Land the decision.** Get `docs/ARCHITECTURE-DECISION-2026-11-22.md`
   merged (owner approval for `main`), and add the one-line frozen
   pointers in `agentic_gateway`, `Autonomous_LLM_Router`,
   `llm-routed-gateway` READMEs (~10 min, prevents re-deciding).
   `llm-gateway/README.md` pointer already exists.
3. **Rebase + slice-review `s0-cost-vector`.** Suggested slice order:
   token-refresh/canary fixes → live ladder → cost vector. Keep
   slices mergeable; demo canaries on branch revision before
   asking owner to merge. Never force-push or merge without approval.
4. **Resolve alias collision + held models** once owner picks
   canonicals (above). Gate: `groq-tools` passes strict audit.
5. **Close P1 correctness issues** (#380, #384 first — they change
   admission/retry behaviour others depend on; then #374/#375/#376;
   then #385; verify under #369). Each needs its acceptance test +
   green suite. Provider-free tests only; live calls stay within
   existing smoke/workload budgets, free routes only.
6. **Refresh VPS inventory read-only** (no config changes):
   channel list, `RetryTimes`, stream overrides, 2FA/proof state,
   versions, resource headroom. Record snapshot with date.
7. **VPS canary (separate explicit authorization):** install sidecar
   loopback-only, separate unit + DB, `RetryTimes=0`, clear forced
   stream overrides — each change is owner-approved, one at a time.
   Gates: one real OpenCode tool loop, failover both directions,
   restart/persistence, rollback drill, resource/load check.
8. **Parity then gradual cutover:** 19 legacy aliases documented
   profile/step mapping (already locally passing), opt-in allowlist,
   one week no client regression, rollback = one config change.
   Default only after that week.
9. **Only after cutover: learning.** S2 grading plugin first.

Small commits to the feature/work branch are encouraged as backup
with secret-scan hooks passing. Pushing to feature branches is normal
git work; merging to `main`, creating repos, opening PRs/issues,
deploying, and VPS config changes are outward-facing — get explicit
owner confirmation first (use the harness `confirm` flow).

## Worth adding (cheap, high-value)

Ordered by value/effort. All keep the 1 GB VPS + stdlib constraints.

1. **One generated status source.** ~10 overlapping HANDOFF/STATUS
   docs contradict each other, and root-level `pytest` collection
   fails misleadingly. Generate a short status page from git log +
   open issues (script in `scripts/`), and regenerate it instead of
   hand-editing docs. Fix/document the root pytest path issue
   (`workload-router/tests` imports bare modules; must run from
   `workload-router/` — add a root `pytest.ini`/conftest note or a
   `make test` target so the next agent doesn't misread it as broken).
2. **`/v1/admin/recalculate-rankings` endpoint** (planned, never
   built) + wire the 6h provider model-list refresh. Manual cron
   today; an endpoint makes ranking fixes a 1-call operation.
3. **Unify telemetry DB story.** Passive (`/dev/shm/telemetry.db`,
   wiped on reboot) vs active (`/tmp/llm_proxy_telemetry.db`) split
   confuses every reader. Document the split in one place, ensure
   `TELEMETRY_DB_FALLBACK` snapshot (#354) is actually set on VPS,
   and make `/v1/tps-stats` say which DB it read.
4. **Category leaderboard endpoints (#331)** off existing
   `model_rankings.yaml` data — small read-only API, unblocks
   external consumers.
5. **Shared alias map data source (#334)** — the alias collision
   keeps recurring because alias→channel truth lives in channel
   tables. One canonical map file, strict-audit enforced.
6. **Catalog truth refresh.** Several legacy chain heads are dead
   (see v1-v2 roadmap alias matrix: cliproxyapi/g4f/nvidia heads
   unavailable in New-API). Regenerate chains from live VPS config
   + verified-free providers only; prune dead entries via the
   existing discovery pipeline (report-only timers already exist).
7. **Model Council (#339) — bounded only.** Best-of-N just for
   `coding-elite` class requests with a hard generation ceiling and
   provider-free tests first. Skip if graded data doesn't justify it.

## Explicitly do NOT do

- Do not build a third router / grow `llm-gateway/tools/router_sidecar.py`
  or the Cloudflare Worker into a second production brain.
- Do not add prompt classification/quota logic to New-API or the
  legacy LiteLLM gateway; brain = sidecar, transport = New-API,
  rollback = LiteLLM frozen.
- Do not call an LLM in the routing path; no dependency >~64 MB RSS.
- Do not bulk-import the 204-provider catalog; no paid calls, no
  guessing one-time credits into unlimited free usage; free-only
  validated at startup (priced route in `free_only` = startup error).
- Do not print/copy/rotate/commit real credentials; keys stay in
  host memory / approved secret sources only.
- Do not claim production readiness from local/synthetic results.
  Every claim needs its gate + date + evidence path.
- Amend the architecture decision in place with a revision line if
  a design disagrees — do not open a sixth design doc.

## Verification commands

```sh
# Sidecar (canonical new code) — MUST run from workload-router/
cd workload-router
python3 -m pytest tests -o addopts= --quiet   # 403 passed on 2026-12-14
python3 tools/verify_release.py

# Legacy gateway
cd ..   # repo root
python3 -m pytest tests -q   # needs venv deps (litellm etc.); bare
                             # system python3 will fail collection —
                             # use uv / project venv per AGENTS.md

# Self-tests (stdlib-only, no venv needed)
python3 src/rotator_library/dynamic_chain.py      # dynamic_chain self-test: OK
python3 src/rotator_library/distributed_gate.py   # distributed_gate self-test: OK
python3 src/rotator_library/cost_efficiency.py    # cost_efficiency self-test: OK

# Git state
git fetch --prune origin
git log --oneline main..origin/s0-cost-vector | head
git rev-list --left-right --count main...origin/s0-cost-vector
```

Note: `rtk pytest` historically collected no tests — run plain
`python3 -m pytest`. Preserve real exit codes; don't pipe through
head/tail when checking pass/fail.

## Key files map

| Area | File |
|---|---|
| Decision + work order | `docs/ARCHITECTURE-DECISION-2026-11-22.md` |
| Canonical spec (legacy) | `SPEC.md` (379 lines) |
| Repo knowledge base | `AGENTS.md` (ignore its Feb-2026 line counts; header direction is current) |
| Sidecar handoff (Nov 2026) | `HANDOFF-CURRENT-newapi-sidecar.md` |
| Sidecar design/roadmap | `workload-router/docs/newapi-design.md`, `newapi-v1-v2-roadmap.md` |
| Sidecar changelog | `workload-router/STATE.md` (last entries authoritative) |
| Compatibility inventory | `workload-router/docs/gateway-compatibility.md` |
| Owner questions | `../llm-gateway/QUESTIONS.md` |
| Frozen-router pointers | `../llm-gateway/README.md` (done); 3 frozen repos pending |

## Evidence caveat

Production (VPS-40) state in this file is the 2026-11-03/05 recorded
snapshot, not freshly verified on 2026-12-14. Local test results
(403 passed) were re-run 2026-12-14. Treat anything marked
"live-proven" as proven in a disposable/local namespace unless a
newer dated VPS snapshot supersedes it.

## Verification correction — 2026-12-14 (Freebuff, fresh clone)

Checked with `git fetch --prune origin` on a fresh Linux clone. The four
items below replace what this handoff said. Everything else still holds.

1. **`s0-cost-vector` is already merged to `main`.**
   `origin/s0-cost-vector` no longer exists on GitHub (branch deleted).
   `main` has `f4f0f41` (2026-12-02, PR #441)
   "Merge s0-cost-vector into main (sidecar, 80 commits; conflicts resolved)".
   That commit has one parent (squash style), so the old branch tip
   `2383c6c` is not an ancestor of `main`. P0 item 1 and ordered step 3
   (rebase plan / slice order) are done. Do not redo them.
2. **The decision doc is already on `main`.**
   `docs/ARCHITECTURE-DECISION-2026-11-22.md` landed in `31241f0`
   (2026-11-22, PR #390) and is byte-identical to this branch copy.
   P0 item 2 and the step-2 merge prep are done. The only branch-only
   content not on `main` is this handoff file and the decision-pointer
   paragraph in `workload-router/README.md`.
3. **Divergence, re-measured.** `docs/architecture-decision-2026-11-22`
   is 2 commits ahead and 74 behind `origin/main` (`029dcc5`,
   2026-12-11). The old "80 ahead / 7 behind" numbers can no longer be
   measured because the branch is gone.
4. **Tests, re-run 2026-12-14** (venv with pytest 9.2.0 + PyYAML, and
   that venv's `python3` first on `PATH`):
   - this branch, `cd workload-router && python3 -m pytest tests -o addopts= --quiet`
     -> **403 passed**
   - `origin/main` worktree, same command -> **524 passed**
   - with bare system `python3` (no pytest) main shows 5 failures in
     `test_verify_pristine.py`, `test_client_feedback.py` and
     `test_oracle.py`; without PyYAML `test_oracle.py` fails one more.
     These are environment failures: `tools/verify_pristine.py` runs
     `python3 -m pytest` as a child, and `test_oracle.py` imports `yaml`.
   - stdlib self-tests `dynamic_chain`, `distributed_gate`,
     `cost_efficiency` all printed `OK` (run on this branch).
5. **Open issues checked live 2026-12-14:** #369, #374, #375, #376,
   #380, #384, #385, #264, #265 are all still open. No change.

Remaining real work is unchanged: P1 issues (#380/#384 first), the alias
collision and held models (owner), the read-only VPS inventory refresh,
and the frozen-repo README pointers. Pointer patch drafts exist but are
not applied or pushed.
