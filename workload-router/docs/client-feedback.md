# Opt-in client verification feedback

`tools/client_feedback.py` connects the existing pristine oracle to the sidecar's
attempt-ID and graded-outcome API. It is a client utility, not another router,
a daemon, a provider adapter, or a production cutover.

## Status and trust boundary

- Off unless invoked. Nothing is installed into OpenCode, Pi or OMP.
- Capture the sidecar response's `X-Router-Attempt-Id` while the target repository
  is clean, before the model's tool edits. Finish once that work attempt ends.
- Verification reuses `tools/verify_pristine.py`, including original tests and
  manifests from the captured base commit. The client's index is not modified.
- Execution requires `--trusted-repo`: this means the owner trusts the repository
  AND the patch being executed. A pristine worktree protects test inputs; it is
  **not** a malicious-code filesystem sandbox. Do not automatically run unreviewed
  generated code, or use this flag merely because a repo has a trusted name.
- Linux `unshare` user/network/PID namespaces block network access during the
  oracle. Credential environment variables and the ordinary HOME are not
  inherited. If isolation cannot start, report `unknown`; never run unsandboxed.
  Files elsewhere on the host are not hidden by this mechanism.
- Tests are repeated three times. Mixed outcomes produce `unknown`; a timeout
  is a failure. No packages are installed. Missing dependencies cannot pass.
- No POST unless `--post` is supplied. Only the bounded verdict, oracle tier,
  elapsed time and attempt ID leave the client. Paths, diffs, headers, provider
  keys, test output and prompts stay local.

## Example adapter/CLI flow

Run from `workload-router/` with the existing Python environment. A client adapter
must supply a JSON mapping of actual response headers; do not fabricate an
attempt ID, use a model's self-report, or scrape it from prompt text.

```sh
# 1. Immediately after receiving the sidecar response, BEFORE tool edits.
python -m tools.client_feedback capture \
  --headers /path/to/local-response-headers.json \
  --repo /path/to/trusted-repo --base HEAD

# 2. After the reviewed work attempt, verify locally. No network POST.
python -m tools.client_feedback finish \
  --attempt-id "$ROUTER_ATTEMPT_ID" --trusted-repo

# 3. Explicitly send that same cached result to the approved sidecar.
# ROUTER_OUTCOME_URL is the complete /v1/router/outcome URL, supplied by the
# operator. ROUTER_OUTCOME_API_KEY comes from the secure launching environment.
python -m tools.client_feedback finish \
  --attempt-id "$ROUTER_ATTEMPT_ID" --trusted-repo --post
```

The capture output contains the attempt ID. An adapter retains it in local task
state, not in an LLM-generated completion. `--state-dir` (a global option, before
`capture`/`finish`) selects a separate owner-only receipt directory; default is
`~/.cache/router-feedback`. `--timeout` caps each test run at 1-180 seconds.

Delivery permits HTTPS or explicit loopback HTTP only, requires exactly the
outcome path, rejects URL credentials/query strings, and ignores environment
proxies. Redirects are not followed with the authorization header.

Receipts are private files serialized per attempt. They bind the attempt to a
base commit and patch hash. Changed HEAD or a changed patch refuses grading.
Repeated finish calls reuse the verified result and do not POST again after
acknowledged delivery. A failed/rejected/timed-out POST is `ambiguous`: it is
**not automatically retried**, even with a different key. Reconcile it with the
sidecar ledger before deciding on any manual recovery. This is at-most-once
attempted delivery, not a claim of exactly-once network delivery.

CLI exits: 0 pass/capture; 2 unknown; 3 scope failure; 4 tampering; 5 test failure;
6 build failure; 7 oracle timeout; 1 refusal or ambiguous delivery. JSON output
contains no raw exception or upstream body. Unknown grades preserve the prior.

## OpenCode, Pi and OMP integration boundary

This is the common adapter contract:

1. Observe the real provider-response headers and bind the attempt to the clean
   repository base before allowing tool edits.
2. Invoke finish after a completed, owner-trusted work attempt, not after every
   intermediate edit/bash call or merely on session idle.
3. Keep local receipts and decide explicitly whether to POST.

Stock OpenCode tool-result events were **not** assumed to expose provider
response headers. No automatic plugin or installed-client configuration was
changed. Header capture stays at the HTTP layer (the tee shim below); the
completed-task-boundary hook is the opt-in grading plugin described after the
tee slice. Clients that cannot correlate an actual attempt must stay ungraded,
rather than guessing.

## OpenCode adapter slice (2026-12-15)

`integrations/opencode_router_tee.py` is an opt-in local tee shim
(`127.0.0.1:8911`) between OpenCode and the router sidecar. OpenCode plugin
hooks (`chat.headers`, `chat.params`, `experimental.chat.system.transform`,
`event`) cannot observe response headers — they only set outbound headers —
so capture happens at the HTTP layer the router already speaks: the shim
observes the real `X-Router-Attempt-Id`, calls `capture()` against a clean
repo (dirty trees skip capture but still proxy, never failing a request),
logs one `observed`/`capture-skipped` JSON line per attempt to
`~/.cache/router-feedback/observations.jsonl`, and streams bytes through
untouched. Manual finishing is still explicit:

```sh
python -m tools.client_feedback finish --attempt-id <id> --trusted-repo [--post]
```

Verified against a fake loopback upstream: 200 passthrough with the header
intact, receipt `delivery=pending` written at the capture base. To use it,
point the `newapi-sidecar` provider baseURL at `http://127.0.0.1:8911/v1`
with `ROUTER_ORIGIN` set to the sidecar origin.

This utility does not trigger semantic escalation, reconfigure models, change
routing policy, or enable live learning. Those depend on trustworthy client
feedback and separate rollout gates.

## OpenCode grading plugin (2027-01-01)

`integrations/opencode_grading_plugin.ts` is an opt-in OpenCode plugin that
finishes the newest pending receipt for the current repository when an
assistant work turn completes. It is a client utility only: nothing installs
or enables it automatically, and the router/routing policy is unchanged.

- Prerequisite: the tee shim above must be in the request path so a real
  `X-Router-Attempt-Id` response header produced a pending receipt. The plugin
  itself does not capture headers and never guesses an attempt ID.
- Trust gate: the plugin is inert unless the real path of the OpenCode worktree
  (or directory) is listed in `ROUTER_FEEDBACK_TRUSTED_REPOS` (comma- or
  newline-separated directories). The listed paths are resolved at startup;
  missing entries are ignored.
- Trigger: one `message.updated` event with an assistant message that has a
  `finish` value other than `tool-calls`, `tool_calls`, `unknown` or `error`,
  has a numeric `time.completed`, has no `error`, and is not a compaction
  summary (`summary: true`). Tool steps, session-idle events and failed or
  aborted messages do not trigger. Each message ID triggers at most once per
  plugin process.
- Action: runs `python3 workload-router/tools/grade_pending.py --repo <worktree>
  --state-dir <state> --trusted-repo --since <plugin-start-epoch>` with the
  Bun shell (fire-and-forget, serialized inside the plugin). Environment:
  `ROUTER_FEEDBACK_STATE_DIR` (default `~/.cache/router-feedback`),
  `ROUTER_FEEDBACK_PYTHON` (default `python3`), `ROUTER_OUTCOME_URL`, and
  `ROUTER_OUTCOME_API_KEY`. `--post` is added only when `ROUTER_OUTCOME_URL`
  is set; the API key is read by the child from the environment and never
  appears on the command line.
- Selection: `grade_pending.py` scans owner-only `*.json` receipts newer than
  `--since` for the same repository with `delivery == pending`, newest first.
  It returns `{"status":"no_pending"}` when there is none, `no_changes` when
  the worktree matches the captured base, or `head_changed` when HEAD moved.
  In those cases the receipt stays pending and the exit code is 0. Otherwise
  it marks older pending receipts for that repository `superseded`, calls
  `client_feedback.finish` once (same trust, timeout, cache and ambiguity
  rules), logs one bounded `graded`/`grade-ambiguous` line to
  `observations.jsonl` (attempt ID, verdict, oracle, delivery, cached), and
  exits like `client_feedback finish`.
- No prompt, diff, header, test output or key is logged by the plugin/helper.
  Verification still executes the patch, so the same trust warning applies:
  this is not a malicious-code filesystem sandbox.

Example opt-in environment (the tee shim must be running and configured):

```sh
export ROUTER_FEEDBACK_TRUSTED_REPOS=/home/owner/src/trusted-repo
export ROUTER_OUTCOME_URL=http://127.0.0.1:8124/v1/router/outcome
# ROUTER_OUTCOME_API_KEY comes from the secure launching environment.
# Add opencode_grading_plugin.ts to the OpenCode plugin list.
```

Checked with provider-free scripted tests: `tests/test_grade_pending.py`
covers trust refusal, no-pending, no-changes, HEAD change, `--since` filtering,
superseding older attempts and one real loopback sidecar POST;
`tests/opencode_grading_plugin.test.ts` covers the trust gate, event filter,
deduplication, argv/env separation and shell failure containment with Bun
mocks. A real OpenCode client run was not available in the authoring
environment, so live client behavior remains to be checked by the owner.

## Semantic vs operational outcomes

The ledger derives outcome classes from `routing_decisions`, so no new client
payload is needed. A graded `fail_build`, `fail_lint`, `fail_test`, `fail_scope`
or `fail_tamper` verdict is `semantic_failure`: it lowers that route's evidence
but does not cool the provider. A provider failure or an oracle `timeout` is
`operational_failure` and follows the normal cooldown path. A clean 200 with no
verdict (or `unknown`) stays `unclassified`, because dispatch is not
correctness. `QuotaLedger.outcomes()` and `/v1/router/diagnostics["outcomes"]`
return these counts. The schema stores only bounded verdict and error class
values, never prompt or message text.

## Provider-free acceptance check

```sh
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 uv run --offline python -m pytest \
  tests/test_grade_pending.py tests/test_client_feedback.py \
  tests/test_verify_pristine.py -o addopts= -q
bun test tests/opencode_grading_plugin.test.ts
```

Run this from `workload-router/` in an environment where `tools` resolves to
`workload-router/tools`. A `tools` package installed in the interpreter's own
site-packages shadows it, and the oracle runs the grading interpreter with a
sanitized `HOME`, so a pytest that lives only in the user site (for example
`~/.local`) is invisible to it and every grade degrades to `fail_test`.

The tests use a real loopback sidecar with scripted provider completions and
fresh Git repositories. They cover successful/failed grades, test tampering,
unknown/no-runner, header/base correlation, staging preservation, private diff
snapshots, namespace isolation, no duplicate POSTs, ambiguous auth rejection,
and redirect refusal. No external provider request or real key is needed.
