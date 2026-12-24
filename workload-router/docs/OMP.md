# OMP integration

OMP (Oh My Pi, `omp`) does not load OpenCode plugins and has no `chat.headers`
hook. The OMP adapter is a standalone extension:

- File: `workload-router/integrations/omp_phase_router.ts`
- Load it for one run: `omp -e workload-router/integrations/omp_phase_router.ts ...`
- Or copy it into `~/.omp/agent/extensions/` for auto-discovery.

## Signals

The adapter mirrors the OpenCode phase-router vocabulary. It sends these
headers on provider requests for the target provider:

- `X-Session-Id`: OMP session identifier from the session manager;
- `X-Phase-Router-Phase`: `plan`, `build_exploration`, `build_iteration`, or
  `build_verification`;
- `X-Phase-Router-Category`: `agentic_coding`, `coding_fix`, `research`,
  `config_change`, `web_search`, `problem_solving`, `simple_question`, or
  `other`;
- `X-Phase-Router-Spec-Strength`: `none`, `light`, `standard`, or `rigorous`;
- `X-Phase-Router-Routing-Model`: the default phase routing target;
- `X-Phase-Router-Score`, `X-Phase-Router-RunnerUp`,
  `X-Phase-Router-Ambiguous`: classifier scores when a prompt was classified.

Environment overrides:

- `OMP_PHASE_ROUTER_PROVIDERS`: comma list of provider names to signal
  (default `vps-gateway`);
- `OMP_PHASE_ROUTER_PHASE` (or `OMP_PHASE`): pin a phase when it is one of the
  four valid phase names.

The sidecar reads `X-Session-Id` for session accounting and maps
`X-Phase-Router-Phase` to a route step (`plan`, `explore`, `implement`,
`verify`). The category and spec-strength headers are reserved for diagnostics
and future routing; the sidecar does not act on them yet.

## How headers reach OMP requests

OMP captures the session model before a turn starts, so calling
`pi.registerProvider(name, { headers })` per turn changes the registry copy
but not the active session model. The adapter keeps the existing resolver and
wraps the session model's `resolveHeaders` function:

- Static provider and model headers remain in the chain.
- Each provider request reads the current tracker state, so phase changes from
  prompt classification or tool failures reach the next request without
  changing model selection.
- No tool approval, payload, or model-selection behavior is changed.
- Non-target providers are not touched.

The wrapper is process-wide on the interned model object. Run one phase-router
OMP session per process; resuming or switching sessions re-applies the wrapper
for the active session.

## Phase rules and compaction

Prompt classification, spec detection (`SPEC.md`, `spec.md`, `SPEC.MD`),
phase transitions, failure counting, and methodology strength match the
OpenCode plugin (`opencode-phase-router`). Three consecutive failed tool
results in a build phase bounce the session back to `plan` once per session;
a successful exploration tool result advances `build_exploration` to
`build_iteration`.

On `session.compacting`, the adapter returns one context line:

`phase-router state: phase=... category=... spec_strength=... routing_model=... consecutive_failures=... bounced=....`

The compaction summary keeps the phase state, and the in-memory tracker keeps
emitting the same headers afterward.

## Verification

Unit tests (Bun):

```sh
bun test workload-router/tests/omp_phase_router.test.ts
```

Local scripted OMP check: point a throwaway `models.yml` provider at a local
capture server, load the extension with `omp -p --no-extensions -e ...`, and
check the captured `X-Phase-Router-*` and `X-Session-Id` headers.

Real sidecar check: run an OMP turn through the sidecar (for example the
loopback tunnel on `127.0.0.1:8124`), then confirm the sidecar received the
headers and recorded the mapped step and session hash in its ledger. The
2026-12-19 VPS-40 verification used a throwaway OMP config, a prompt classified
as `agentic_coding`, and a captured header bundle at the sidecar port.
