# gateway-40 checkout state, captured 2026-12-02

Forensic snapshot, not a feature. Nothing here is applied by CI or by the gateway.
It exists so the production checkout at `vps-40` can be reconstructed and so the
next person does not repeat the wrong rollout assumption in task-board `#1425`.

## What the box was running

| item | value |
|---|---|
| host | `vps-40` (hostname `llm-gateway`) |
| path | `~/LLM-API-Key-Proxy` |
| branch | `work/gateway-catalog` |
| HEAD | `1b2ec0bf9e6ecf81e3c5a3ae8fe1ffd8000d4cec` |
| vs `origin/main` | 42 behind, 17 ahead |
| vs `origin/work/gateway-catalog` | 0 ahead, 6 behind (tip was `2adc52c`) |
| uncommitted tracked edits | 13 files, +733 / -128 |
| untracked files | `config/model_capabilities.yaml`, `config/router_config.yaml.broken-crax-20261116T062000Z` |

## What was actually at risk

The 17 commits ahead of main were **already pushed** to `origin/work/gateway-catalog`,
so no committed work was unique to the box. Two things were:

1. `box-local-changes.patch` - the uncommitted diff against the box's own HEAD.
   The same files were rewritten afterwards by `9fb1c06` ("enforce provider limits
   and free-policy fail-closed", +2500/-74), so much of this patch is probably a
   stale, superseded variant of work that is already on the branch. It is kept
   because "probably" is not "verified", not because it should be applied.
2. `model_capabilities.yaml` - **absent from both `origin/main` and
   `origin/work/gateway-catalog`, and read at runtime** by
   `src/proxy_app/router_core.py` from `<config dir>/model_capabilities.yaml`.
   It holds explicit vision-capability overrides. This is the one genuinely
   load-bearing file that existed only on the box; it is preserved here.

`config/router_config.yaml.broken-crax-20261116T062000Z` was a debug copy of a
broken config and was deliberately **not** preserved.

The patch was scanned for `sk-`, `ghp_`, `xai-`, bearer tokens and
`password=`-style assignments before commit: no matches.

## Why no rollout happened

Task-board `#1425` listed "update the checkout to `origin/main` (fast-forward)"
as step 1. On this box that is not a fast-forward: the branch is 17 ahead and
the working tree carries 13 modified files. Following it would have discarded
both, with the untracked `model_capabilities.yaml` unrecoverable.

The deployed unit at `/etc/systemd/system/reorder-chains.service` also differs
from `scripts/reorder-chains.service` in this repo:

| setting | deployed | repo unit |
|---|---|---|
| `--canary-state` / `--check-canary` | absent | present |
| `ExecStartPost` gateway restart | commented out (line 34) | active |
| `ReadWritePaths` | `.../config` | `.../config` and `.../data` |

Installing the repo unit as-is therefore adds a ~5 s `llm-gateway` restart every
30 minutes that the box does not do today. Keep that line commented unless the
restart is wanted.

## Next steps

1. Reconcile `work/gateway-catalog` (23 ahead of main, 90 behind) as its own
   piece of work. It is not a deploy step and should not be done blind.
2. Only after that, install the canary unit with `ExecStartPost` still commented,
   then run one tick and prove one revert.

The canary itself fails safe: `TELEMETRY_DB_PATH` is `/dev/shm/telemetry.db`,
which is wiped on reboot, and `should_revert()` returns early on
"insufficient samples", so an empty database causes no action rather than a
wrong revert.
