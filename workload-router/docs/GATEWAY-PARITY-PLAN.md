# Gateway parity plan for the sidecar (built locally, not deployed)

Date: 2026-12-23. Branch: `work/stage3-record-20261222` working tree (no commit,
no push, no deploy, no restart, no live provider request).

Goal: bring the legacy gateway's model groups, intelligence tiers, health
probing and periodic re-add of recovered models into the sidecar, without a new
service, dependency, Redis, second database, or paid use, and within the 1 GB
VPS budget.

## 1. What exists before this change

| Capability | Legacy gateway (`:8000`, `preserve` branch) | Sidecar (`:8124`) before |
| --- | --- | --- |
| Model groups | 17 virtual models in `config/virtual_models.yaml`, chains of 7-30 entries | 22 accepted aliases map to 2 profiles and 8 steps; legacy tiers collapse |
| Intelligence tiers | `config/tier_config.yaml` floors and exponents `w`; `model_rankings.yaml` quality scores (237 loaded) | No intelligence field, no floor, no tier term |
| Group-aware ordering | `reorder_chains` every 30 min; quality + telemetry composite | Per-request `score_route` by cost, failure prior and time; no intelligence |
| Auto add/update from available models | `regenerate_chains` every 6 h from `providers_database.yaml`; health probe in the same run | `newapi_operator.py catalog` manual refresh only |
| Health probing | Gateway cron probes provider models (`provider_status.db`) | None in the sidecar; recovery only by cooldown expiry plus the next real request |
| Re-add of recovered models | Same regenerate cycle adds recovered models; weekly recheck is report-only | Cooldown rows expire; one real success clears them |
| Auto-disabled channels | Gateway has its own disabled-provider logic | New-API has 47 auto-disabled channels; sidecar channels 63-67 are enabled; timers off |
| Verified time-to-correct-result | Not in gateway | Grading contract and `oracle_ms` exist; no per-route summary endpoint |
| Extra services | cron + timers | none |

The legacy gateway does not serve OpenCode today: OpenCode points to the
sidecar on `127.0.0.1:8124/v1`.

## 2. What is missing and what this build adds

| Gap | Built now | Not built (deferred) |
| --- | --- | --- |
| Legacy tiers collapse to one profile/step | `model_groups.py`: 22 `AliasGroup` entries with profile, step, tier, intelligence floor and exponent `w`; values mirror `tier_config.yaml` | Semantic prompt classifier; alias-specific expert rules |
| No intelligence scores | Separate `route_intelligence` table; `SIDECAR_INTELLIGENCE_COST` term in `score_route`; hard `intelligence_floor` for scored routes; unknown scores stay eligible with a penalty | Auto-download from Artificial Analysis; S4 shadow prices |
| Ranking ingest needs PyYAML | Stdlib parser for both gateway ranking formats, JSON snapshot `config/model_intelligence.json` (247 models), operator preview/apply with explicit overrides | Automatic ranking refresh |
| No health state or probing | `route_availability` (`healthy`/`degraded`/`disabled`), `probe_results`, recovery probes in one in-process thread, cooldown-expiry trigger, 1-token cap, quota/capacity check, paid routes never probed | Hedged requests; multi-upstream retries |
| Auto re-add | Probe success or any real success clears cooldown and re-enables the route; 3 consecutive failures mark it `disabled`; later successful probe re-adds it | Named permanent-disable workflow beyond `disabled` + probe backoff |
| Auto chain update | `chain_snapshot` computes the current per-alias order with the request-path policy; maintenance worker refreshes it; `chain_snapshots` table stores it | Persisting chains to OpenCode client config (client uses sidecar aliases) |
| Auto-disabled New-API channels | `AdminClient.enable_channel` only for `sidecar:*` channels; `recheck-channels` operator command; optional pre-probe re-enable | Re-enabling non-sidecar channels (owner scope) |
| Verified time stats | `route_stats`: graded passes, semantic failures, time-to-correct-result = provider time + `oracle_ms`; `/v1/router/routes` | S3 entry-tier DP ladder; OpenCode grade adapter |
| Observability | `/v1/router/chains`, `/v1/router/routes`; diagnostics add `availability`, `intelligence`, `probes_24h`, `chains` | Dashboard |

## 3. Behaviour of the new controls

- **Tier floors.** `coding-elite`, `chat-elite`, `agent-oracle`, `agent-metis`
  use floor 0.55 and `w=3`; `coding-smart`, `chat-smart`, `agent-build` 0.45
  and `w=2`; `coding-fast`, `chat-fast`, `agent-explore` 0.20 and `w=1`;
  `title-fast`, `chat-rp` 0.10; `glm5-elite`, `agent-momus` 0.40;
  `agent-librarian` 0.35; `coding-free`, `safe-coding`, `p0-minimax-m3` use the
  gateway default 0.30 and `w=2`. Public aliases `auto`, `auto-chat`,
  `auto-code`, `auto-coding` keep floor 0.
- **Unranked models stay eligible.** A route with no score is not blocked; it
  pays `intelligence_cost * w * floor` in score (default
  `intelligence_cost = 0.02`). A scored route below the floor is infeasible
  (`intelligence_floor`). A scored route at or above the floor pays nothing.
  This avoids an outage on the current live routes, which are newer than the
  checked-in ranking files.
- **Health probing.** Off by default (`SIDECAR_PROBE_ENABLED=0`). When enabled,
  one daemon thread inside the existing sidecar process checks
  degraded/disabled routes whose cooldown has expired. It sends one
  non-streaming completion with `max_tokens` (default 1) through the existing
  audited relay alias. Before sending, it checks `capacity(16 input, 1 output)`
  so exhausted quota or `min_interval` skips the probe. Paid routes are never
  probed. Probes are stored in `probe_results`, not `routing_decisions`, so
  client-graded evidence is unchanged.
- **Disabled and re-add.** A real failure sets `degraded` and mirrors the
  cooldown end as `next_probe_at`. Probe failures use the same exponential
  cooldown; after 3 consecutive failures (`SIDECAR_PROBE_DISABLE_AFTER`) the
  route becomes `disabled` and is excluded from ranking and dispatch. A
  successful probe clears the cooldown and returns the route to `healthy` and
  to every chain it serves. Real traffic after cooldown expiry still recovers a
  route without any probe.
- **Chain order.** Request routing already sorts live on each request. The new
  snapshot exposes that same order per alias (tiers, floor, score, reason,
  availability), refreshed at startup and every 30 minutes by default when the
  worker is enabled.
- **Channels.** Optional `recheck-channels --apply` or
  `SIDECAR_PROBE_REENABLE_CHANNELS=1` re-enables only channels named
  `sidecar:*` that New-API set to status 3, and only for configured sidecar
  routes. Other New-API channels are never touched.
- **Rollback safety.** New state is in new tables (`route_availability`,
  `probe_results`, `route_intelligence`, `chain_snapshots`); `routes.metadata`
  and existing columns keep their old shape, so release `28e65f3` or `67b9d29`
  can still open the same ledger. Worker and probes are off unless env enables
  them. Restore the ledger backup before any old release that predates the
  Stage 1 columns, as before.

## 4. Files changed

- New: `model_groups.py` (alias groups, ranking parser, snapshot I/O).
- New: `health_probe.py` (probe config, probe execution, channel recheck,
  chain snapshot, maintenance worker).
- New: `config/model_intelligence.json` (247 ranked models, stdlib JSON).
- New: `deploy/newapi-sidecar.env.example` (documented optional env).
- Changed: `quota_ledger.py` (new tables and methods; hooks in `finish` and
  `cooldown` for availability; route stats; diagnostics fields).
- Changed: `route_policy.py` (`Work` tier fields, intelligence floor and
  penalty, `disabled_ids`).
- Changed: `newapi_runtime.py` (alias tier into `Work`, disabled exclusion).
- Changed: `newapi_server.py` (tiered alias descriptions, `/v1/router/chains`,
  `/v1/router/routes`, optional worker start/stop in `serve()`).
- Changed: `newapi_catalog.py` (`enable_channel` for `sidecar:*` channels).
- Changed: `newapi_operator.py` (`intelligence`, `health`, `chains`,
  `recheck-channels`).
- Tests: `test_model_groups.py`, `test_tier_routing.py`,
  `test_health_probe.py`, `test_routing_control_api.py`.

## 5. New environment settings (all optional, default off)

| Name | Default | Effect |
| --- | --- | --- |
| `SIDECAR_PROBE_ENABLED` | `0` | Starts the in-process probe loop |
| `SIDECAR_CHAIN_REFRESH_ENABLED` | `0` | Starts the chain snapshot loop (worker starts if either is on) |
| `SIDECAR_MAINTENANCE_INTERVAL_SECONDS` | `60` | Probe loop check interval |
| `SIDECAR_CHAIN_REFRESH_SECONDS` | `1800` | Chain snapshot refresh interval |
| `SIDECAR_PROBE_MAX_TOKENS` | `1` | Probe output cap (1-32) |
| `SIDECAR_PROBE_TIMEOUT_SECONDS` | `10` | Probe timeout (1-60) |
| `SIDECAR_PROBE_INCLUDE_LIMITED` | `1` | Allow probing rate-limited free routes when capacity allows; `0` probes only `free_unlimited` |
| `SIDECAR_PROBE_DISABLE_AFTER` | `3` | Consecutive failures that mark a route `disabled` |
| `SIDECAR_PROBE_REENABLE_CHANNELS` | `0` | Re-enable `sidecar:*` channels set to status 3 before probing (needs admin env) |
| `SIDECAR_PROBE_MAX_ROUTES` | `32` | Per-cycle route cap |
| `SIDECAR_INTELLIGENCE_COST` | not set (uses `0.02`) | Policy price per missing intelligence floor unit |

Invalid values fail startup closed, like the existing env parsing.

## 6. Ordered steps

### Done locally (no VPS change)

1. Read the gateway tier, ranking, reorder and regenerate code and the sidecar
   runtime, ledger, policy and server code.
2. Add alias groups and ranking ingest (`model_groups.py`) and generate the
   snapshot.
3. Add the separate intelligence, availability, probe and chain tables and
   hooks in the ledger.
4. Add tier floor/penalty to scoring and disabled exclusion to ranking.
5. Add probe scheduler, channel recheck, chain snapshot and maintenance worker.
6. Add operator commands, HTTP endpoints and env example.
7. Add provider-free tests and run the suite.

### Owner-gated steps (status on 2026-12-24)

1. [done, PR #491] Review the working tree and focused tests; merge to `main`
   (owner gate).
2. [done] Choose a deploy window; back up `/var/lib/newapi-sidecar/ledger.db`,
   the unit and `sidecar.env`; keep release `28e65f3` for rollback.
3. [done] Deploy the merged release to a new
   `/opt/newapi-sidecar/releases/<hash>` directory and update the single
   `ExecStart` path.
4. [done] Run `newapi_operator.py intelligence --snapshot <release>/workload-router/config/model_intelligence.json`
   as a preview; add explicit scores for live models that are missing from the
   rankings (`/etc/newapi-sidecar/scores.json`), then run with `--apply`.
   Only the snapshot match was applied (`router-code` 0.6287);
   `router-auto` and `router-balanced` stay unranked until measured scores
   exist.
5. [done] Restart only the sidecar unit; check `/health`, `/v1/router/diagnostics`,
   `/v1/router/chains`, `/v1/router/routes`.
6. [part] Turn on one feature at a time in `sidecar.env`: first
   `SIDECAR_CHAIN_REFRESH_ENABLED=1`; after a day set
   `SIDECAR_PROBE_ENABLED=1`. Leave `SIDECAR_PROBE_REENABLE_CHANNELS=0` until
   you accept sidecar channel re-enable. Chain refresh is on and verified;
   probes are still off and wait for clean real traffic.
7. [open] Observe for one week (Stage 4): probe count, recoveries, disabled routes,
   graded passes, time-to-correct-result, New-API channel status.
8. [standby] Rollback: stop the sidecar, restore the previous release path and the
   saved ledger, restore the unit, `daemon-reload`, start. The new tables are
   ignored by older releases; do not downgrade before restoring a pre-Stage-1
   ledger backup.

## 7. Verification and limits

Local checks run in this session are listed in `STATE.md` and the audit record.
They are provider-free and use temp databases only. Not verified here: live
sidecar behaviour, real probe quota spend, New-API channel re-enable against
the live admin API, real traffic grading, VPS memory with the worker on (the
worker adds one thread and small SQLite rows). No VPS file, database, unit or
channel was changed; no service was restarted; no live provider request was
sent.
