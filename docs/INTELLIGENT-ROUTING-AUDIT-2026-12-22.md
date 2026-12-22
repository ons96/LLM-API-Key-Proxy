# Intelligent routing system: audit, research and plan (2026-12-22)

Scope of this note: an honest audit of the routing system as it exists in this
repository, the research already recorded and refreshed, the design decisions
taken or deferred, the one improvement implemented in this session, its test
evidence, and the ordered next steps. It amends nothing in
`docs/ARCHITECTURE-DECISION-2026-11-22.md`; it follows it.

## 1. What could and could not be inspected

| Asset | Access in this session | Result |
| --- | --- | --- |
| `ons96/LLM-API-Key-Proxy` (`main`, `81dc42f`, 2026-12-20) | Full clone, history, remote branches, open issues and PRs | Audited |
| `workload-router/` sidecar | Full source, 38 test modules, run locally | Audited and changed |
| VPS 40 live services, New-API options/channels, SQLite DBs, `.env` | **No SSH key or host access from this sandbox** | **Not inspected** |
| `ons96/llm-provider-manager` (private) | GitHub metadata/tree only, not cloned | Not audited beyond metadata |
| `ons96/task-board` (private) | Issue search through the GitHub integration only | Context only, not audited |

Everything below about live deployment state comes from repository documents
and is historical, not a fresh measurement. No credential was read, printed or
stored. No live provider call was made. No VPS file, service or database was
touched.

## 2. Current architecture (as recorded in the repo)

The binding decision is **one brain, one transport**
(`docs/ARCHITECTURE-DECISION-2026-11-22.md`):

| Layer | Component | Owns |
| --- | --- | --- |
| Brain | `workload-router/` Python sidecar (stdlib only) | profile/step classification, quota reservation and ledger, cooldowns, cost ordering, failover decision, attempt grading |
| Transport | New-API on `:8001` (`RetryTimes=0`) | channels, provider keys, model mapping, channel priority |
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
session.
