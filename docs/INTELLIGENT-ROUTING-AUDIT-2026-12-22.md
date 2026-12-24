# Intelligent routing system: audit, research and plan (2026-12-22)

Scope of this note: an honest audit of the routing system as it exists in this
repository, the research already recorded and refreshed, the design decisions
taken or deferred, the one improvement implemented in this session, its test
evidence, and the ordered next steps. Section 13 is the staged implementation
plan that follows the live audit. It amends nothing in
`docs/ARCHITECTURE-DECISION-2026-11-22.md`; it follows it, with one recorded
revision about the live transport instance.

## 1. What could and could not be inspected

| Asset | Access in this session | Result |
| --- | --- | --- |
| `ons96/LLM-API-Key-Proxy` (`main`, `81dc42f`, 2026-12-20) | Full clone, history, remote branches, open issues and PRs | Audited |
| `workload-router/` sidecar | Full source, 38 test modules, run locally | Audited and changed |
| VPS 40 live services, New-API options/channels, SQLite DBs, `.env` | Read-only SSH on 2026-12-22; `.env` and secret files were not read | Audited; see section 12 |
| `ons96/llm-provider-manager` (private) | GitHub metadata/tree only, not cloned | Not audited beyond metadata |
| `ons96/task-board` (private) | Issue search through the GitHub integration only | Context only, not audited |

Sections 2-11 were written before live access; statements there about live
deployment state come from repository documents and are historical. Section 12
records the later read-only live audit. No credential value was read, printed
or stored. No live provider call was made. No VPS service was restarted and no
VPS database was written.

## 2. Current architecture (as recorded in the repo)

The binding decision is **one brain, one transport**
(`docs/ARCHITECTURE-DECISION-2026-11-22.md`):

| Layer | Component | Owns |
| --- | --- | --- |
| Brain | `workload-router/` Python sidecar (stdlib only) | profile/step classification, quota reservation and ledger, cooldowns, cost ordering, failover decision, attempt grading |
| Transport | New-API on `:3000` (`RetryTimes=0`) | channels, provider keys, model mapping, channel priority |
| Rollback | Legacy FastAPI gateway / LiteLLM path on `:8000` | unchanged fallback path |

Client traffic is OpenAI-compatible and uses the stable aliases `auto`,
`auto-code`, `auto-chat`, plus 19 legacy aliases. The sidecar reserves quota
per `(provider, model, key)` before dispatch, settles actual usage from the
response, records one `routing_decisions` row per attempt, and accepts a
client-verified verdict (`pass`, `fail_test`, ...) through
`POST /v1/router/outcome`. Correctness evidence comes only from that verdict.
Key files: `newapi_runtime.py` (execution), `quota_ledger.py` (state),
`route_policy.py` (scoring), `router_state.py` (sessions/cache),
`newapi_server.py` (HTTP surface), `newapi_operator.py` (operator CLI).

Known deployment facts from docs and issues (not re-verified): the strict
sidecar canary on `:8124` is gated; open PRs `#484`-`#488` are unmerged; task
board `#1462` says gateway VPS-40 runs an unpushed commit and needs an owner
decision before `main` can be deployed.

## 3. Audit against the mission requirements

| Requirement | State | Evidence / gap |
| --- | --- | --- |
| Canonical model identity vs provider route | Partial | `route_id`, `model_id`, `key_id`, `alias` are distinct; `docs/model-management.md`, `config/model_identity.yaml`, `scripts/check_model_identity.py` in the gateway. No automatic cross-provider equivalence registry in the sidecar. |
| Automatic model discovery and sync | Partial | `newapi_operator.py catalog` fetches `/models`, rejects empty/malformed responses and preserves the last-good catalog; never deletes OpenCode entries. Scheduled automatic refresh is not wired in the sidecar. |
| Discovery is not availability | Done | Catalogue fetch sends no completions; dispatch existence is separate. |
| Error classification | Done | `provider_adapter.py` maps HTTP/timeout/network/schema failures to bounded classes; request-shape and auth errors are not treated as provider outages. |
| Per-route / per-key / model health and cooldown | Done | Ledger `cooldowns` table keyed by `(provider, model, key)`; 401/403 are key-wide (`model="*"`). |
| Exponential backoff, jitter, capped cooldown | **Missing before this change, now implemented** | Section 6. |
| Explicit breaker states (healthy/degraded/unhealthy/permanent) | Partial / deferred | Cooldown is a time window with an implicit half-open probe: the next request after expiry is the probe. There is no named "degraded" or permanent state. |
| Background recovery probes | Not present in sidecar | Expiry plus real traffic is the recovery path. The gateway owns synthetic probes and writes `provider_status.db`; the sidecar only reads that snapshot (`docs/provider-status.md`). |
| Multi-upstream rapid retry before cooldown | Not present | Only a bounded warm-cache wait exists (`_warm_wait`). No evidence yet that retries reach a different hidden upstream; deferred until measured. |
| Quota-aware routing | Done | `quota_ledger.py`: per-axis reservations (rpm/rpd/tpm/tpd/credits/money day/month), learned ceilings only tighten, free classes `free_unlimited`/`free_limited`/`free_credits`/`paid`/`unknown`, paid excluded under `free_only`. |
| Hedged requests | **Missing, deferred** | Specified in `DESIGN-v2-verified-routing.md` §7.1 for `free_unlimited` routes only. Not implemented; see section 5. |
| Task classification and model selection | Partial | Deterministic classifier in `newapi_runtime.py` (`prepare`, `classify_auto`) and phase headers; scored selection (`score_route`, `rank_routes`) with expected cost/success. The multi-tier ladder S3 and shadow-priced quota S4 are designed but not built. |
| Performance tracking and learning | Done for S0-S2 | Attempt records, cost vector split (`cost_money`, `cost_opportunity`, `elapsed_s`), client verdicts and `oracle_ms`; Thompson sampling over top-N. Beta priors are updated only by real verdicts. |
| Free-only guardrail and paid kill switch | Done | `free_only` excludes priced routes at scoring time and reports them in diagnostics; startup logs priced routes. |
| Atomic config, rollback, last-known-good | Done | Operator preview/apply is two-phase; catalog preserves last-good; sidecar DB backups; cutover has a one-flag rollback. |
| Tests | Done | 38 modules; provider-free; suite run in section 7. |

## 4. Research summary

Existing evaluations in this repository already cover the candidates and remain
the basis for the decisions:

- `docs/oss-routing-key-mgmt-eval.md`: LiteLLM Router gives cooldowns,
  `allowed_fails`, retry policies and optional background health checks, but no
  free-fleet quota classes, no cross-instance persistence without Redis and no
  multi-key free rotation. `semantic-router` is suitable only for optional
  tier-2 classification.
- `docs/newapi-vs-litellm-eval.md`: New-API is the best control-plane product
  of the three, but its tags are billing-shaped; it is used here as transport
  only, with `RetryTimes=0` so retries stay visible to the ledger.
- Refreshed check of current alternatives:
  - **OmniRoute** (MIT, current docs): quota-aware fallback, cooldown breaker
    `{consecutiveFailures, cooldownMs}` where a success resets the counter, and
    deterministic cost/latency ordering. It validates the chosen direction
    (cooldown after consecutive failures, reset on success) but is a JS
    service with its own quota-share engine and would duplicate the sidecar
    and the transport.
  - **9Router**: Next.js gateway with model combos and account-level fallback,
    plus token-compression features. Heavier runtime; adds paid-tier guidance
    and token rewriting that this system does not need and that would change
    request content.
  - **LiteLLM**: proactive health-check routing exists (`background_health_checks`,
    `enable_health_check_routing`, `allowed_fails_policy`), but requires the
    LiteLLM proxy stack; the gateway already embeds the LiteLLM SDK.

None of the candidates provides the combination this system needs: free-class
quota ledger, client-verified correctness grading and cost-vector ordering in
one lightweight stdlib process. No new dependency was added.

## 5. Decisions taken, deferred or rejected

- **Kept** the one-brain/one-transport split and the 1 GB VPS budget
  (stdlib-only sidecar, no new service, no Redis).
- **Implemented**: adaptive cooldown (section 6). It is the part of §5 of the
  mission that was clearly missing and that can be verified locally without
  provider access.
- **Deferred hedging** (`DESIGN-v2` §7.1): the value is real for streaming
  TTFT, but the current adapter uses blocking `urllib` calls in one synchronous
  request thread. Cancelling a losing request that is blocked in a read is not
  reliable without a cancellable transport, and a losing non-cancelled request
  still consumes quota and needs a settlement that does not penalise a healthy
  route. Doing it correctly needs: an async or abortable transport, an
  `unlimited`-only eligibility gate on both legs, a separate "hedged loser"
  settlement in the ledger, and live TTFT data to choose the delay. Shipping a
  partial version risks double spend without measured benefit.
- **Deferred background recovery probes**: the cooldown expiry plus the next
  real request already acts as a half-open probe at zero extra quota cost.
  Synthetic probes would spend limited free quota and duplicate the gateway's
  existing probe writer. Revisit only if real traffic shows routes staying
  unavailable because no request ever retries them.
- **Deferred multi-upstream rapid retry**: not enough evidence that retries
  reach a different hidden upstream; the request layer must not multiply
  retries across the sidecar and New-API (`RetryTimes=0` already prevents
  that).
- **Deferred named breaker states and permanent-disable**: a time window with
  persisted streak gives most of the value. Permanent states need an explicit
  rediscovery or operator action model that does not exist yet.
- **Rejected**: adopting OmniRoute, 9Router or LiteLLM Proxy, a second
  database, or adding an LLM call to the routing path.

## 6. Implemented improvement: adaptive circuit-breaker cooldown

File: `workload-router/quota_ledger.py`.

Before: every failure of a given class produced the same fixed delay
(`rate_limit` 30 s, `upstream_failure` 15 s, `timeout` 5 s, `network_error`
10 s, `invalid_response` 60 s, `provider_rejection` 300 s), never escalated
and never used jitter. A route that failed ten times in a row looked identical
to one that failed once.

After:

- Each cooldown row stores a `consecutive` failure streak. An existing DB is
  migrated in place by adding the column with default 1 (no destructive
  migration, no backup required for a single added column).
- Router-computed delay is `base * 2 ** (streak - 1)`, capped at 900 s
  (3600 s for `provider_rejection`, which includes auth/permission problems),
  multiplied by a uniform jitter in `[0.8, 1.2]`. The streak is clamped at 8
  so the exponent is bounded.
- A provider-stated `Retry-After` or quota reset time is a floor and is never
  shortened or jittered away.
- A successful settlement (`finish(success=True)`) deletes the cooldown rows
  for that route and key, including a key-wide auth row, and resets the streak
  to 1 for the next failure. A failed settlement does not reset it.
- `cancel()` still releases only reservations that never reached the network.
- The first failure keeps the old base delay, so an isolated failure is not
  punished more than before.

This implements exponential backoff, jitter, a cap, and recovery on real
success from mission §5, without changing scoring, quota accounting or the
HTTP contract.

## 7. Tests and validation evidence

New file: `workload-router/tests/test_cooldown_backoff.py` (7 tests): jitter
bounds on first failure; exact doubling and cap with deterministic jitter;
provider retry/reset hints as floors; success clears streak and cooldown;
key-wide auth cooldown, cap and clearing by a successful sibling model;
failed attempt does not reset the streak; old ledger schema migration.

Commands run (from `workload-router/`, Python 3.12, pytest 9.2.0 in a
throwaway venv):

```text
python -m pytest tests/test_cooldown_backoff.py tests/test_quota_ledger.py \
    tests/test_route_policy.py tests/test_newapi_runtime.py -o addopts= -q
-> 75 passed

python -m pytest tests -o addopts= --quiet
-> before the change: 5 failed, 519 passed
-> after the change:  5 failed, 526 passed
```

The same 5 failures occur on the unmodified tree in this sandbox:
`test_client_feedback.py::test_oracle_uses_captured_base_not_head`,
`test_oracle.py::test_yaml_edit_is_validated`, and
`test_verify_pristine.py::test_acceptance_{3,7,8}`. They are pre-existing and
environment-dependent (the oracle fixture runs git/pytest inside temporary
repos), not regressions from this change. Re-running the two oracle tests with
explicit git author/committer variables did not change the outcome.

Not verified here: any live New-API or provider behavior, a running sidecar,
VPS RSS, or the effect of backoff on real traffic. No live call was made.

## 8. Manual steps required

None for local use. To deploy later (owner action, not done here): merge the
branch to `main`, pull on the host, and restart the sidecar unit. The schema
column is added automatically on first open of the existing `sidecar.db`.
Rollback is a code-only revert; the extra column is ignored by older code only
if the older code does not run `INSERT` without a column list. Older releases
use `INSERT INTO cooldowns VALUES (...)` with five values, so before running an
old release against a migrated DB, restore the pre-upgrade DB backup or drop
the `consecutive` column. Keep a DB copy before downgrading.

## 9. Remaining work and recommended next steps

Section 13 replaces this list with a staged plan based on the live audit.
Where the two differ, section 13 applies.

Ordered by value per unit of risk:

1. **Merge or close the pending sidecar PRs** (`#484`, `#485`, `#487`,
   `#488`) after review; they hold route/phase work and chain ordering that
   supersede duplicates.
2. **Reconcile VPS-40 with `main`** (task board `#1462`, owner decision) so
   later changes can be deployed without overwriting host-only work.
3. **Observe the new backoff in real traffic** through diagnostics and logs
   for a week. If routes stay silent after cap expiry, add a low-cost
   half-open probe or adjust the cap.
4. **Hedging for `free_unlimited` stream requests** only after an abortable
   transport and a loser-settlement path exist; keep it off by default.
5. **S3 ladder and S4 shadow prices** as designed in
   `DESIGN-v2-verified-routing.md`; they are blocked on graded data volume,
   not on code.
6. **Scheduled catalogue sync** from the operator `catalog` primitive, with
   last-good preservation, only if the manual/operator-triggered refresh
   proves insufficient.

## 10. Progress record

Session checkpoint appended to `workload-router/STATE.md`; brief note added to
`workload-router/README.md`. This file is the persistent record for the next
session, including the staged plan in section 13.

## 11. Pending PR review and merge check (2026-12-22)

Read-only review of PR heads `#484` (`30d500f`), `#485` (`63903d5`), `#487`
(`02cbdc7`) and `#488` (`a57cb22`). No PR was merged, nothing was pushed and
nothing was deployed. All four merge cleanly onto `main` alone.

- **#484 + #485:** one text conflict in
  `workload-router/tests/test_newapi_server.py` (both append a test at the end
  of the file). Keeping both tests gives 115 passed in the focused run
  (`test_quota_ledger`, `test_route_policy`, `test_newapi_server`,
  `test_newapi_runtime`). Claim gap: the PR body says the context-window ledger
  values for the three routes were raised to 400000, but no such change is in
  the diff or on `main`; it can only be live host state. Recheck before deploy.
- **Local backoff branch + #484 + #485:** one text conflict in
  `workload-router/STATE.md` (checkpoint sections); `quota_ledger.py`
  auto-merges. After keeping both checkpoints, the focused run including
  `test_cooldown_backoff.py` gives 122 passed.
- **#487 (OMP adapter):** Bun 1.3.14 tests pass (10 tests, 40 expects); no
  secret patterns. The docs rely on the `X-Phase-Router-Phase` to route-step
  mapping that exists only in #484, so merge #484 first. The docs also state a
  2026-12-19 VPS-40 live verification that the PR body says was not re-run;
  treat it as unconfirmed. Risk: `installResolver` calls the captured
  `model.resolveHeaders` unbound and does not restore it on a session model
  change. Nits: phase override headers can disagree, `COUNTMATCHES` would fail
  if a rule already has the `g` flag, and sessions without an id share the
  default `omp-session` id.
- **#488 (chain ordering, cache affinity):** no blockers. Focused checks in a
  temp copy passed 111 tests plus 13 subtests, using `--noconftest` because
  full app dependencies are not installed here. Risks: measured-time ordering
  ignores `min_samples`; `data/chain_probe_timings.json` has no writer in the
  PR; cache affinity can promote a warm candidate with no time prediction;
  the legacy warm-cache bump now runs only when `_smart_fx is None`; the
  `router_core` wiring is not tested. Not checked against VPS-40 telemetry.
- **SSH access:** OpenSSH is present and outbound SSH works from this sandbox
  (handshake reached `github.com:22`). No VPS host or key is available in the
  environment yet. Live VPS 40 inspection is still pending credentials.

Suggested order after the owner accepts the findings: merge #484, then #485
(resolve the test-file conflict), then #487 (after #484 and a live OMP check),
then the local backoff branch (resolve the `STATE.md` conflict), and handle
#488 separately after a decision on its risks. Full-suite run and live checks
remain before any deploy, which also needs task-board #1462 resolved.

## 12. Live VPS 40 read-only audit (2026-12-22)

Access was provided with a dedicated SSH key in project secrets. A temporary
iptables rule allowed this sandbox (`51.81.243.221`) to reach port 22; the host
uses raw iptables (no `ufw`) with a custom `BB-SSH` chain. All commands were
read-only. No service was restarted, no database was written, and `.env` and
secret files were not read. Only names and non-secret paths/URLs from
`/etc/newapi-sidecar/sidecar.env` were inspected.

### Host baseline

- Host `llm-gateway`, Ubuntu. Uptime 11 days. Memory 952 MiB total, 629 MiB
  used, 322 MiB available. Root disk 48G, 33% used.
- Active: `llm-gateway.service` (:8000, `/home/ubuntu/LLM-API-Key-Proxy`),
  `new-api.service` (:8001, `/opt/new-api`, user `newapi`), a second New-API on
  :3000 (`/home/ubuntu/new-api`, user `ubuntu`), `newapi-sidecar-canary.service`
  (127.0.0.1:8124), `cliproxyapi.service` (127.0.0.1:8317) and
  `zeroclaw.service` (127.0.0.1:8080).
- `router-sidecar.service` is disabled. The only running sidecar is the unit
  named `newapi-sidecar-canary.service`.
- Health: gateway `/health` returned 200; New-API `/api/status` returned 200 on
  both :8001 and :3000.

### Sidecar live state

- The base unit starts `/opt/newapi-sidecar/releases/ec88ffd/newapi_server.py`,
  but drop-ins override it to release `67b9d29` and `User=root`, `Group=root`.
  It listens on 127.0.0.1:8124. Release `67b9d29` is from Dec 15 and runs as
  root. This unit override (root plus an HTTP listener) is a hardening risk to
  review.
- Non-secret environment: `NEWAPI_BASE_URL=http://127.0.0.1:3000/v1`,
  `SIDECAR_DB=/var/lib/newapi-sidecar/ledger.db`, host 127.0.0.1, port 8124.
  The live sidecar therefore uses the :3000 New-API instance, not :8001 as the
  architecture note assumed.
- Two New-API instances exist:
  - :3000 `/home/ubuntu/new-api/one-api.db`: 65 channels (ids 2-67), 18
    enabled, 47 status 3 (auto-disabled), `RetryTimes=0`. Includes channels 63
    `sidecar:router-auto`, 64 `sidecar:router-code`, 65
    `sidecar:router-balanced`, 66 `sidecar:gw-chat`, 67 `sidecar:gw-code`.
  - :8001 `/opt/new-api/data/one-api.db`: 25 channels (ids 3-27), 23 enabled,
    2 disabled, `RetryTimes=0`.
- Deployed code in `67b9d29` already contains `PHASE_ROUTE_STEPS` and
  `min_interval_seconds` (the #484 changes), but not semantic outcome classes
  or the adaptive backoff from this branch.
- Ledger `/var/lib/newapi-sidecar/ledger.db` (376 KB plus 4.1 MB WAL):
  - 3 routes, all `context_window=400000`, `output_limit=32000`,
    `shadow_price=1.0`, `latency_ms=2000`: `router-auto`
    (`deepseek/deepseek-v4.1-flash-1214-free`, profiles `auto-chat`,
    min_interval 0), `router-code` (`qwen3-coder-next:free`, profiles
    `auto-coding`, min_interval 7.5), `router-balanced`
    (`openai/gpt-oss-120b`, both profiles, min_interval 0).
  - 105 routing decisions: 68 success, 37 failure. 91 in the last 7 days;
    latest completed 2026-12-22 06:02 UTC. Failures: 19 `provider_rejection`,
    6 `rate_limit`, 5 `invalid_response`, 5 `timeout`, 2 `upstream_failure`.
    Successes by route: auto 25/38, balanced 19/33, code 24/34.
  - 7 cooldown history rows, 0 active. Schema has the old 5 cooldown columns
    (no `consecutive`); the new code migrates it on first open. The old
    release also lacks `routing_decisions.verdict`; main's existing migration
    adds it when a newer release opens the DB.
  - `/var/lib/newapi-sidecar` also holds the older `sidecar.db` and about 60
    ledger backups (many `pre-audit` copies from Dec 10-12). Not a correctness
    problem, but pruning is a reasonable follow-up.

### Gateway and task-board #1462

- `~/LLM-API-Key-Proxy` is on `preserve/gateway-40-live-20261210` at `a7a588b`,
  tracking a pushed remote branch and tag
  `preserve/gateway-40-live-20261210/build-20261222-1-a7a588b`.
- Commit `1b2ec0b` exists and is an ancestor of both HEAD and the pushed remote
  branch, so the preservation premise of #1462 is stale. The branch's last two
  commits are `f0b5d0b` (chain ordering and cache-affinity #1564) and `a7a588b`
  (vision catalog test).
- Four runtime config files are modified in the working tree and uncommitted:
  `catalog.json.gz`, `providers_database.yaml`, `router_config.yaml`,
  `virtual_models.yaml`. A checkout or reset must account for them.
- Branch divergence against `main` (`81dc42f`): merge base `3e55c49`; 39 commits
  only on the preserve branch and 42 only on main. PR #488 head (`a57cb22`) is
  neither an ancestor nor a descendant of the preserve branch; its chain
  ordering/cache affinity overlaps `f0b5d0b`. Merging both needs an owner
  decision.
- Task-board #1462 comment on 2026-12-22 confirms the branch push and leaves
  the merge/cutover decision with the owner.

### Corrections to repo-only assumptions

- The one-brain/one-transport note says New-API :8001 is the transport. The
  live sidecar actually calls New-API on :3000. Choose one transport instance
  and update the architecture note before deploying sidecar changes.
- PR #484 is still open, but its phase-header and min-interval behaviour is
  already in live release `67b9d29`; the 400000 context-window values mentioned
  in the PR body are confirmed in the live route metadata.
- The running sidecar is called a canary and runs as root via a drop-in; a
  production deploy must fix or explicitly accept that unit layout.

### Not done

- No file, unit, firewall rule or database on VPS 40 was changed by this
  audit. The temporary SSH allow rule and the Freebuff key remain until the
  owner removes them.
- No live provider request was made. No upgrade was tested against a copy of
  the live ledger. No gateway checkout or restart was performed.

## 13. Staged implementation plan from live state (2026-12-22)

This is the implementation plan requested by mission section 11. It starts from
the live audit in section 12, not from the repository-only assumptions in
sections 2-9. The constraints stay the same: free-only, standard-library
Python, one brain and one transport, no new service, no Redis, no second
database, and a fit within the 1 GB VPS memory budget. Changes that merge code
or write to VPS 40 remain owner-gated.

### Stage 0: owner decisions and access cleanup (blocks deployment)

| Item | Decision or action | Why it blocks |
| --- | --- | --- |
| 0.1 Transport | Choose one New-API instance: `:3000` (used by the live sidecar) or `:8001` (named in the architecture note). Record the choice in `docs/ARCHITECTURE-DECISION-2026-11-22.md` and in the unit environment. Keep `RetryTimes=0`. Do not merge the two New-API databases. | A sidecar deploy would otherwise keep the architecture note and live wiring inconsistent. |
| 0.2 Gateway state | Choose how to reconcile `preserve/gateway-40-live-20261210` with `main` and PR #488, and how to handle the four uncommitted runtime config files. Resolve task-board #1462. | No `main` gateway deploy can be safe while host-only commits and runtime config edits are unreconciled. |
| 0.3 Merge approval | Approve the PR merge order in Stage 1 and any future deploy window. | `main` carries the deploy trigger; merges are owner approval. |
| 0.4 Sidecar unit | Approve either a non-root dedicated user and one clear release path, or record an explicit exception for the current root drop-in layout. | The live unit runs as root on an HTTP listener with conflicting drop-ins. |
| 0.5 Access cleanup | After Stage 2 has copied the live ledger, remove the temporary iptables allow rule for `51.81.243.221`, remove the Freebuff public key from `ubuntu@40.233.101.233:~/.ssh/authorized_keys`, and delete or rotate the `VPS40_*` project secrets if no more access is needed. | Temporary access should not remain open longer than the work requires. |

Gate for Stage 0: written decisions for 0.1 and 0.2, merge approval for 0.3,
and a recorded unit and access decision for 0.4 and 0.5.

#### Stage 0 owner decisions (2026-12-22)

- 0.1 Transport: use the existing New-API on `:3000`. The architecture note is
  updated; the live unit environment already matches.
- 0.2 Gateway state: leave the legacy gateway untouched for now. Defer PR #488
  and the #1462 preserve-branch reconciliation.
- 0.3 Merge approval: approved #484, #485, #487, #489 in that order. Any future
  deploy window still needs separate owner approval.
- 0.4 Sidecar unit: resolved 2026-12-22: run as the `newapi` user with one
  base-unit `ExecStart` release path and no active drop-ins. See the Stage 3
  result for the permission changes the helper needed.
- 0.5 Access cleanup: keep the temporary VPS 40 access open for now.

### Stage 1: repository-only merge cleanup (no deployment)

Risk: low to medium. All tests are provider-free.

1. Land #484, then #485. Keep both tests when resolving the
   `tests/test_newapi_server.py` conflict. Run the focused set
   (`test_quota_ledger`, `test_route_policy`, `test_newapi_server`,
   `test_newapi_runtime`); the dry run gave 115 passed. Check that the new
   migration adds the `verdict` column to an old ledger copy.
2. Land #487 after #484. Fix the unbound `resolveHeaders` call, verify the
   phase-header to route-step mapping, and run the Bun tests. Treat its
   2026-12-19 VPS-40 check as unconfirmed until a live OMP test is run.
3. Land #489 (this branch) after resolving the `STATE.md` conflict with #484
   and #485. Run the cooldown and focused tests; the dry run gave 122 passed.
4. Handle #488 only after the Stage 0.2 gateway decision. Before merge, fix
   ordering that ignores `min_samples`, decide whether
   `data/chain_probe_timings.json` gets a writer or is removed, fix the
   warm-candidate edge and add a test for the `router_core` wiring. Its chain
   ordering overlaps preserve-branch commit `f0b5d0b`.

Gate: owner-approved merges; focused tests green; full suite shows only the
same five environment-dependent failures seen on the untouched tree. No
service restart or deploy in this stage.

#### Stage 1 result (2026-12-22)

- #484 merged as `48367b4`; #485 merged as `fc81781`. The
  `tests/test_newapi_server.py` conflict kept both appended tests and the
  focused set passed 115 tests. On a pre-upgrade live-ledger copy, opening with
  the merged code preserved every count and added `verdict`, `cost_money`,
  `cost_opportunity`, `elapsed_s`, and `oracle_ms`; no verdict rows existed yet.
- #487 merged as `b4f34f0`. The wrapped resolver now calls the original with
  `baseResolve.call(model, signal)`, and a new test proves `this` stays the
  model; 11 Bun tests passed. The 2026-12-19 live OMP check remains unconfirmed.
- #489 is rebased onto the new `main`; the `STATE.md` conflict kept both
  sections. This record merges with #489.
- #488 stays open pending the Stage 0.2 gateway decision.

### Stage 2: migration and rollback proof on a copied live ledger

Risk: low for the live system if the live DB is only read. This stage writes
only to a copy in an isolated folder.

1. With the owner's access still in place, take a read-only snapshot of
   `/var/lib/newapi-sidecar/ledger.db` (including WAL state) and copy it to the
   sandbox. Do not open the live DB for writes.
2. Open the copy with the Stage 1 code. Check that the migration is idempotent
   and preserves the 3 routes, 105 decisions, and 7 cooldown history rows, and
   adds the expected columns (`consecutive`, `verdict`). Compare counts and
   values before and after.
3. Repeat on a second copy to prove that a second open changes nothing.
4. Run a rollback drill: restore the pre-upgrade copy and start the older
   live release against the restored copy. Confirm that older code's
   five-column `INSERT INTO cooldowns VALUES (...)` works only on the restored
   schema, and record the restore-before-downgrade step.
5. Start the sidecar locally against the migrated copy on loopback and check
   health and diagnostics without provider calls. Check memory use stays
   reasonable for the 1 GB host.

Gate: exact row and route counts preserved, migration idempotent, rollback
works on the restored copy, and local startup is healthy. If any check fails,
fix the migration and rerun this whole stage before Stage 3.

#### Stage 2 result (2026-12-22): passed with #484 applied; one hard dependency found

- Snapshot: copied `/var/lib/newapi-sidecar/ledger.db` and its WAL read-only
  (no VPS write, service not touched) to the sandbox. `integrity_check` is
  `ok`. Counts: 3 routes, 105 routing decisions, 7 cooldowns, 1260
  quota_windows, 3 quota_limits, 12 cache_observations.
- Hard dependency found: code from `main` and from PR #489 alone cannot load
  the live routes. `Route.__init__()` fails with
  `unexpected keyword argument 'min_interval_seconds'`; the live release
  `67b9d29` stores that field in route metadata, and only PR #484 defines it.
  With PR #484 code all 3 routes load (values 0.0, 0.0, 7.5). This makes the
  Stage 1 order (#484 before any deploy of #489) mandatory, not optional.
- Migration with #484 code, then checked against the #489 copy: all table
  counts stay the same. `routing_decisions` gains `verdict`, `cost_money`,
  `cost_opportunity`, `elapsed_s`, `oracle_ms`; `cooldowns` gains
  `consecutive` (all 7 existing rows get the default 1). The 29 original
  decision columns and 5 original cooldown columns keep identical values.
- Idempotency: a second open leaves schema, rows, file hash and WAL size
  unchanged. `integrity_check` stays `ok`.
- Rollback drill: old release `67b9d29` code (copied read-only from
  `/opt/newapi-sidecar/releases/67b9d29`) writes a cooldown on the restored
  pre-upgrade copy. On the migrated schema the same write fails with
  `table cooldowns has 6 columns but 5 values were supplied`. The
  restore-before-downgrade rule is confirmed.
- Local loopback start (#484 code, migrated copy, no provider calls):
  `/health` returns 200 `{"status": "ok", "service": "newapi-sidecar"}` and
  `/v1/router/diagnostics` returns 200. Peak RSS was about 34 MB, which fits
  the 1 GB host.
- Not done: no live provider request, no VPS write, no service restart. The
  live canary keeps writing, so the snapshot is a point-in-time read-only
  copy. Stage 2 does not start the full `serve()` startup because that calls
  the New-API admin audit against the live transport.

### Stage 3: controlled sidecar deployment (owner-gated)

Preconditions: Stage 0 decisions, Stage 1 merged, Stage 2 passed, and a deploy
window approved by the owner.

1. Fix the unit layout chosen in Stage 0.4: one clear `ExecStart` release path,
   the chosen user, loopback-only binding, and no hidden drop-in override.
   Save the current unit files first.
2. Take a fresh live ledger backup, verify it opens, and keep the old release
   available for rollback.
3. Restart only the sidecar unit, not New-API or the gateway. Check health and
   diagnostics, then make one real request only if the owner allows live
   provider traffic. Confirm a new decision row and cooldown columns appear,
   the transport URL matches the Stage 0.1 choice, and both New-API instances
   still have `RetryTimes=0`.
4. Rollback is: restore the old unit and release, restore the saved ledger
   backup, then restart the sidecar. Test or rehearse this path if the first
   live request shows errors, missing routes, or memory pressure.

Gate: health 200, one real request succeeds if allowed, ledger writes a new
row, memory stays within budget, and no priced route is active. Otherwise roll
back and stop. Do not cut over gateway traffic in this stage.

#### Stage 3 result (2026-12-22): deployed and healthy, no live test request

- Owner approved deployment, the `newapi` user, and no live provider request.
- Backed up unit files and a consistent live ledger snapshot to
  `/root/newapi-sidecar-stage3-20261222T233950Z/` (`unit.tar.gz`, `ledger.db`,
  and the moved `exec.conf`, `root.conf`, `limits.conf`). Backup integrity was
  `ok`; counts matched the live baseline (3 routes, 105 decisions, 7 cooldowns,
  1260 quota windows, 3 quota limits, 12 cache observations).
- Installed release `28e65f3` at `/opt/newapi-sidecar/releases/28e65f3` and
  checked key-file SHA-256 values against the archive. Replaced the base unit
  with one `ExecStart` path, `User=newapi`, `Group=newapi`, and folded the old
  drop-in restart limits into the unit. `DropInPaths` is empty.
- Kept `/etc/newapi-sidecar/sidecar.env` at `600 root:root` because systemd
  reads `EnvironmentFile` as root; making it group-readable would let the
  New-API transport read sidecar keys. The first start failed because the proof
  helper runs as `newapi`: `/var/lib/newapi-sidecar/proof.err` was `root:root`
  and the TOTP seed was not group-readable. Changed `proof.err` to
  `newapi:newapi 600` and `/etc/newapi-channel-proof/totp.seed` to
  `root:newapi 640`, then the service started.
- Running state: `active`, process user `newapi`, PID 272341, listener on
  `127.0.0.1:8124` only; `MemoryCurrent` about 24 MiB against `MemoryMax=128M`;
  `NRestarts=0`; `/health` returned 200; authenticated
  `/v1/router/diagnostics` returned 200. Diagnostics: attempts preserved
  (`success` 68, `failure` 37), outcomes `operational_failure` 37 and
  `unclassified` 68, `free_classes` `{free_limited: 2, free_unlimited: 1}`,
  `paid_routes` 0, active cooldowns 0.
- Ledger after migration: `integrity_check` was `ok`; counts were unchanged
  (3 routes, 105 decisions, 7 cooldowns, 1260 quota windows, 3 quota limits,
  12 cache observations). New columns present: `verdict`, `cost_money`,
  `cost_opportunity`, `elapsed_s`, `oracle_ms`; `cooldowns.consecutive`.
- No real provider request was sent. `new-api.service` and
  `llm-gateway.service` stayed active; both `/api/status` endpoints returned 200
  and both databases kept `RetryTimes=0`. New-API and gateway PIDs were
  unchanged.
- Rollback: stop `newapi-sidecar-canary.service`, extract `unit.tar.gz` into
  `/etc/systemd/system`, restore `ledger.db` from the backup directory (remove
  the live DB, WAL and SHM first, then copy it as `newapi:newapi 0600`),
  restore the seed/log permissions if wanted, run `daemon-reload`, then start
  the service. Old release `67b9d29` remains. Restore the ledger before any
  downgrade because old code uses five-column cooldown inserts.
- Stage 4 observation starts from this point. No gateway cutover was done.

### Stage 4: observe for one week and tune with data

Risk: low. No new code unless a measured defect appears.

- Record the pre-change baseline from the live ledger: 68/105 successes, with
  25/38 on `router-auto`, 19/33 on `router-balanced`, and 24/34 on
  `router-code`; 19 of 37 failures are `provider_rejection`.
- Check diagnostics and logs for success rate by route, failure classes,
  cooldown lengths, and routes that stay silent after the cap expires.
- Do not claim improvement without before/after measurements from the same
  kind of traffic. Tune one default at a time and add a test for each change.
- Prune old ledger backups only under a simple retention rule, keeping at
  least the latest clean backup and the pre-upgrade backup.

### Stage 5: deferred improvements (only with evidence)

These stay out of the current PR and need a new plan and tests before work:

- Background recovery probes: only if real traffic shows routes staying
  unavailable after cooldown expiry. Real requests are the first probe path
  because they cost no extra quota.
- Multi-upstream rapid retries: only after measurement shows that retrying the
  same endpoint reaches a different hidden upstream and improves success.
- Hedging: only after an abortable transport, a separate settlement path for
  the losing request, and a `free_unlimited`-only gate exist; off by default.
- Named breaker states and permanent disable: only after an operator workflow
  for rediscovery and re-enable exists.
- Scheduled catalog sync: only if the existing operator-triggered `catalog`
  command proves insufficient; keep last-good data and never delete working
  entries on a failed fetch.
- S3 ladder and S4 shadow prices: only after enough client-graded outcomes and
  a live S2 feedback adapter exist.

### Plan rules and current position

- Each stage ends with an updated `STATE.md` and this audit record. Do not
  start the next stage until the current gate passes.
- Keep existing working functionality, use one rollback path, and never add
  a paid route, new service, dependency, Redis, or second database.
- The owner gates are: merge to `main`, any VPS write or service restart,
  runtime config edits, firewall/key changes, and any paid usage.
- Current position: Stage 3 deployed on 2026-12-22 with owner approval.
  Release `28e65f3` runs as `newapi` on loopback `127.0.0.1:8124`; health and
  authenticated diagnostics returned 200, ledger counts were preserved,
  New-API and the gateway were not restarted, and no live provider request was
  sent.   Stage 4 observation is next; the gateway and #488 stay untouched.
  Temporary VPS 40 access remains open by owner choice.

## 14. Gateway parity build (2026-12-23, local only, not deployed)

The owner asked to bring the gateway's model groups, intelligence tiers, health
probing and periodic re-add of recovered models into the sidecar, with no new
service or paid use, and to build everything recommended. The full plan, gap
table and ordered steps are in
`workload-router/docs/GATEWAY-PARITY-PLAN.md`. Summary of what was built in the
working tree (no commit, push, deploy, restart or live provider request):

- **Groups and tiers.** `workload-router/model_groups.py` gives each of the 22
aliases a profile, step, tier, intelligence floor and exponent `w` matching
`config/tier_config.yaml` (e.g. `coding-elite` floor 0.55, `w=3`;
`coding-fast` 0.20, `w=1`). Public profiles keep floor 0.
- **Intelligence ingest.** A stdlib parser reads both gateway ranking formats
and a committed JSON snapshot (`workload-router/config/model_intelligence.json`,
247 models). Scores live in a separate `route_intelligence` table, not in
`routes.metadata`, so old releases still read the ledger for rollback. Scoring
adds a hard floor for scored routes below the requested tier and an
intelligence-gap penalty (default 0.02 per floor unit times `w`); unranked
routes stay eligible.
- **Health state and probing.** New `route_availability`, `probe_results` and
`chain_snapshots` tables. An optional in-process daemon (off by default) probes
degraded/disabled free routes after cooldown expiry with one tiny completion,
respecting quota capacity and `min_interval`. Paid routes are never probed.
Probes stay out of `routing_decisions`. Three consecutive failures mark a route
`disabled` and remove it from chains; a later successful probe (or any real
success) clears cooldown and re-adds it.
- **Auto chain update and channels.** A chain snapshot computes the live
per-alias order and can refresh on a timer. `AdminClient.enable_channel`
and `recheck-channels` re-enable only `sidecar:*` channels with status 3.
- **Observability and operator tools.** `/v1/router/chains`,
`/v1/router/routes` (per-route health, intelligence, graded passes and
verified time-to-correct-result = provider time + `oracle_ms`), diagnostics
fields, and operator commands `intelligence`, `health`, `chains`,
`recheck-channels`.
- **Tests.** Four new provider-free test modules
(`test_model_groups.py`, `test_tier_routing.py`, `test_health_probe.py`,
`test_routing_control_api.py`).

Still deferred: semantic prompt classifier, automatic ranking download, S3
entry-tier ladder, S4 shadow prices, hedging, multi-upstream retries, and
OpenCode grade adapter. New environment switches default to off; the owner
decides merge, deploy window, env enablement and the explicit score overrides
for live models missing from the rankings. No VPS file, database, channel or
unit was changed.
