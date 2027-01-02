# LLM API Key Proxy

This repository contains the LLM gateway for the Oracle VPS (`VPS-40`) and the
workload router that now serves it. The current architecture is one router
brain and one transport (`docs/ARCHITECTURE-DECISION-2026-11-22.md`):

| Layer | Component | Address |
| --- | --- | --- |
| Router brain | `workload-router/` sidecar (stdlib Python, SQLite ledger) | `127.0.0.1:8124` |
| Transport | New-API (`RetryTimes=0`) | `127.0.0.1:3000` |
| Retired rollback | legacy FastAPI/LiteLLM gateway | `:8000`, stopped and disabled on VPS-40 on 2026-12-27 |

The sidecar is the single client-facing endpoint. It serves 22 model aliases,
including `auto`, `auto-chat`, `auto-code`, `auto-coding`, the agent aliases
(`agent-build`, `agent-explore`, `agent-librarian`, `agent-metis`,
`agent-momus`, `agent-oracle`), and the legacy aliases (`chat-smart`,
`coding-fast`, `coding-smart`, `coding-elite`, ...). The legacy gateway stays
in `src/` only as the documented rollback; the second New-API copy on `:8001`
was retired on 2026-12-26. See `workload-router/STATE.md` for the latest
recorded state and checkpoints.

## Quick start (provider-free sidecar tests)

Run from `workload-router/` with Python 3.12 and `pytest` installed:

```sh
cd workload-router
python3 -m pytest tests -o addopts= -q
```

Sidecar operation, deployment and rollback commands are in
`workload-router/docs/OPERATIONS.md`, `workload-router/docs/DEPLOYMENT.md` and
`workload-router/docs/operator-commands.md`. Live operation needs New-API,
channel proofs and the owner-only sidecar environment file
(`/etc/newapi-sidecar/sidecar.env` on VPS-40). Keep keys and provider URLs out
of the repository.

## Client use

Clients call the OpenAI-compatible sidecar endpoint at
`http://127.0.0.1:8124/v1`:

```sh
# Model list (22 aliases)
curl http://127.0.0.1:8124/v1/models \
  -H "Authorization: Bearer $SIDECAR_CLIENT_KEY"

# Chat request
curl -X POST http://127.0.0.1:8124/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "Authorization: Bearer $SIDECAR_CLIENT_KEY" \
  -d '{"model":"auto-chat","messages":[{"role":"user","content":"Hello"}],"max_tokens":32}'
```

The sidecar also serves `/v1/responses`, `/v1/embeddings`, `/v1/router/route`,
`/v1/router/outcome`, `/v1/router/chains`, `/v1/router/routes`,
`/v1/router/diagnostics` and `/healthz`. Responses carry routing headers such
as `X-Router-Deployment`, `X-Router-Capability` and `X-Router-Attempt-Id`;
request logs never store prompts or keys. `workload-router/docs/newapi-design.md`
and `workload-router/docs/newapi-v1-v2-roadmap.md` describe the staged design.

## Repository layout

| Path | Role |
| --- | --- |
| `workload-router/` | New-API sidecar router: routing policy, quota ledger, provider adapter, probe/chain tools, tests and docs. |
| `src/` | Legacy FastAPI/LiteLLM gateway (frozen rollback), still covered by its tests. |
| `config/` | Legacy gateway configuration (virtual models, rankings, policies). |
| `scripts/`, `tests/` | Legacy gateway scripts, verifier and tests. |
| `docs/` | Architecture decision, routing audit, cutover plan, verifier policy and deployment notes. |

## Documentation

- `docs/ARCHITECTURE-DECISION-2026-11-22.md`: one router brain and one transport.
- `workload-router/README.md`: sidecar design, verification and operators.
- `workload-router/STATE.md`: chronological checkpoints and current live state.
- `workload-router/docs/client-feedback.md`: client-verified grading (S2).
- `workload-router/docs/INTELLIGENT-ROUTING-AUDIT-2026-12-22.md`: routing audit and staged plan.
- `workload-router/docs/OPENCODE.md` and `workload-router/docs/OMP.md`: client integration.
- `docs/VERIFIER-POLICY.md`: what the verifier gate runs and why.

## Opt-in client verification feedback (S2)

`workload-router/tools/client_feedback.py` binds a real sidecar attempt ID
(`X-Router-Attempt-Id`) to a clean pre-edit base, grades the patch with the
pristine oracle (`workload-router/tools/verify_pristine.py`), and optionally
posts one bounded verdict (`verdict`, `oracle`, `duration_ms`, `attempt_id`)
to the sidecar. Grading requires explicit trust and never runs automatically
for untrusted repositories.

`workload-router/integrations/opencode_router_tee.py` is an opt-in loopback
tee shim that observes the real response header and captures the pending
attempt. `workload-router/integrations/opencode_grading_plugin.ts` is an
opt-in OpenCode plugin that finishes the newest pending attempt when an
assistant work turn completes. It is inert unless the repository worktree is
listed in `ROUTER_FEEDBACK_TRUSTED_REPOS`. See
`workload-router/docs/client-feedback.md` for setup, the trust gate and limits.

## Verification

CI runs the router/gateway test workflows (`.github/workflows/routing-tests.yml`,
`.github/workflows/verifier.yml`) and the protected-path review. The full
repository verifier and financial-safety contract are described in
`docs/VERIFIER-POLICY.md`, `docs/FINANCIAL_ADMISSION_CONTRACT.md` and
`docs/IMPLEMENTATION_STATUS.md`. Those financial-safety lanes are implemented
and tested locally but are not enabled in production routing.

## Legacy gateway (rollback only)

The FastAPI/LiteLLM gateway in `src/` is stopped on VPS-40 and kept as the
documented rollback. Its local entry point and configuration are:

```sh
python src/proxy_app/main.py --host 127.0.0.1 --port 8000
```

Legacy configuration lives in `config/` (`virtual_models.yaml`, router and
ranking settings). Historical gateway documentation remains in `docs/`;
`docs/workload-router-cutover-plan.md` records the cutover and rollback
contract.
