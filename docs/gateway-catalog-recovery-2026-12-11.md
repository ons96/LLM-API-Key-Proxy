# Gateway catalog recovery (#1470), measured 2026-12-11

Verdict: nothing needs porting. Item A is already on `origin/main` from a
different PR, and Item B is four modules of which one is already on main and
three are superseded by modules main grew separately.

The live gateway process on :8000 was not touched or restarted to produce this
note. All measurements are from `git`, not from a running service.

## Item A - Responses API tool/usage translation: already landed, DROP

The issue listed seven branch-only functions. All seven exist on
`origin/main` today:

| symbol | occurrences on origin/main (src + tests) |
|---|---|
| `_responses_input_to_messages` | 4 |
| `_responses_tools_to_chat` | 4 |
| `_responses_tool_choice_to_chat` | 5 |
| `_to_responses_usage` | 5 |
| `_responses_sse` | 9 |
| `_upstream_error_status` | 17 |
| `forwardable_upstream_status` | 11 |

Landing order:

- `1918245` `fix(responses): translate tools, results and usage; keep the
  provider's own status (#452)`
- `ec84dff` `fix(gateway): fixed phrase for local 500 errors (#461)`

Main's tests are also larger than the branch's, so this is a forward port, not
a copy:

| test file | origin/main | branch `95ed4cd` |
|---|---|---|
| `tests/test_responses_sse.py` | 306 lines | 192 lines |
| `tests/test_upstream_status_forwarding.py` | 267 lines | 150 lines |

Cherry-picking the three branch commits (`95ed4cd`, `02216b9`, `1b2ec0b`)
conflicts in both source files and both test files, because main already holds
a newer version of the same behaviour. Call: **drop**, no PR.

## Item B - free-only policy and quota ledger

| module | lines on branch | on origin/main | call |
|---|---|---|---|
| `routing/quota_ledger.py` | 634 | present, byte-identical (md5 `1d832cae`) | done, no action |
| `routing/free_policy.py` | 312 | absent | drop, second implementation |
| `routing/chain_order.py` | 229 | absent | drop, superseded |
| `routing/decision.py` | 70 | absent | drop, superseded header |

### `free_policy.py` - DROP

Main enforces the same rule in three live places: `router_core.free_only_mode`
(line 920), `ProviderConfig.is_available(free_only_mode)` (line 468, which
rejects any provider without `free_tier_only` when the mode is on), and the
`free_tier_models` filtering at lines 1549, 2028-2031, 2462-2471, 2712.
`routing/tier_classifier.py` covers the capability side (`model_meets_floor`).
Keeping a second policy module would mean two sources of truth for a rule that
fails closed.

Two small gaps are worth recording rather than losing:

1. `filter_model_ids()` drops paid ids from an OpenAI-compatible `/v1/models`
   response. Main has no such filter: `git grep free_tier_models
   origin/main -- src/proxy_app/main.py` returns nothing. Port this alone if a
   client is seen listing paid ids.
2. `free_only_from_disk()` reads `free_only_mode` straight from
   `config/router_config.yaml` without building a router. Useful to scripts and
   probes, ten lines, no dependency on the rest of the module.

Neither gap justifies the other 300 lines.

### `chain_order.py` - DROP

Main does the same job in three modules that are already wired:

- `routing/chain_selector.py`: `ChainSelector.select()` (pure), `on_error`,
  `load_capabilities`, `model_meets_floor`, `to_debug_header`.
- `routing/policy_dispatch.py`: `plan_dispatch` / `apply_plan` with
  `policy_dispatch_enabled` defaulting off.
- `rotator_library/scoring_engine.py`: `rank_models_for_virtual`,
  `rank_specific_model`.

The one idea main lacks is the shrunk reliability estimator
(`wilson_lower_bound`, `reliability`). It is a genuine improvement for models
with few samples, but it only matters once ranking is measured to be noisy on
small `n`, and `scoring_engine` already blends telemetry. Recorded as a
follow-up idea, not a port.

### `decision.py` - DROP

It adds an `X-Gateway-Decision` response header carrying a reason code. Main
already has `routing/decision_observer.py` for the observation and
`chain_selector.to_debug_header` for the `X-Route-Chain` header. Grep confirms
`X-Gateway-Decision` appears nowhere on main, so this would be a new
caller-visible header with no caller asking for it and no acceptance test.
Small and reversible: revive in about twenty minutes if a client wants it.

## Net result

- Code ported: none.
- Code deleted: nothing; the branch stays parked as history.
- Follow-ups recorded: `/v1/models` free filtering, `free_only_from_disk`
  helper, Wilson lower bound as a ranking idea.
- #1462 is unaffected by this and remains the next gateway item.
