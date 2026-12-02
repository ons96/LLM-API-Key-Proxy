# Verifier policy (#1422)

The verifier is the authority for "does this change pass?". It is deliberately
un-editable by the meta-loop.

## What the verifier is

`scripts/verify.py` runs three pinned stages and its **exit code is the sole
pass criterion**:

1. the existing pytest suite (the modules CI already gates on),
2. the golden routing replay (`scripts/replay_routing.py` against
   `scripts/golden/routing_replay.json`),
3. the quality-floor check (`scripts/quality_floor.py`).

A non-zero exit from any stage means the change does not pass. Nothing else
(an LLM opinion, a label, a comment) can turn a failing verifier into a pass.

## Verifier changes require human review

Changes to the verifier or its tests require human review. The protected paths
are listed in `.github/CODEOWNERS`:

- `tests/`
- `scripts/replay_routing.py`, `scripts/golden/`, `scripts/quality_floor.py`
- `scripts/verify.py`, `scripts/check_protected_paths.py`
- `src/proxy_app/telemetry/`
- `.github/workflows/`, `.github/actions/`, `.github/CODEOWNERS`

The `protected-paths` job in `.github/workflows/verifier.yml` fails any pull
request that touches a protected path unless a human (not the PR author, not a
bot) has approved the pull request. The auto-merge workflows skip such pull
requests. With GitHub branch protection requiring the `Verifier / protected-paths`
and `Verifier / verifier` checks, a pull request that edits the evaluator
cannot auto-merge.

## Golden replay

`scripts/replay_routing.py` replays the pinned traces in
`scripts/golden/routing_replay.json` through the workload-router routing core
and diffs the outcome against the pinned expectations. The script never
regenerates expectations; changing the golden file is a human-reviewed change
because the golden file is protected.

It also replays a second set of traces against the live
`config/virtual_models.yaml`, the one file the meta-loop may rewrite (#1440).
Each `chain_replay` trace pins a virtual model, its capability, and
`min_chain_entries`: the fewest distinct candidates that chain may keep. A
trace fails when the virtual model disappeared, when its chain fell below the
pinned minimum (a chain reduced to one entry no longer has a fallback), or when
the router selects a model that is not in the configured chain. Without this,
a config edit could not change any replay outcome, because the synthetic
deployments in the golden file never read the config.

## Quality floor

`scripts/quality_floor.py` verifies that every virtual model keeps a valid
intelligence floor (`I_floor` in `config/tier_config.yaml`) and that every
chain keeps at least one candidate meeting that floor whenever benchmark data
exists. Chains without any benchmark row are reported as unverified, not
failed: unknown quality is not low quality.

Wholesale unknown is a failure. Two declared minimums guard the difference:

- `MIN_BENCHMARK_COVERAGE` (5%): the share of configured chain entries that
  have benchmark data. A rankings file that stops grounding the chains fails.
- `MAX_UNVERIFIED_CHAIN_SHARE` (50%): the share of chains with no benchmark
  data at all. A config whose chains were gutted keeps almost no verifiable
  chain, so this is what catches it.

Both are calibrated against the committed config (27/343 entries benchmarked
= 7.9%, 4/18 chains unverified) and the gutted-config fixture in
`tests/test_gutted_config.py` (16/18 chains unverified).

## Regression test

`tests/test_gutted_config.py` regenerates a copy of the config with every
chain cut to one entry and asserts that the replay, the quality floor, and
`scripts/verify.py` all exit non-zero on it, while the committed config still
exits 0. `scripts/verify.py --config PATH` exists only so that test can point
the config-dependent stages at the fixture; CI always runs against the
committed config.

## Branch protection

`main` requires the `verifier` and `protected-paths` checks, one approving
review, and up-to-date branches. `enforce_admins` is on, so the rule applies to
the repository owner as well; a change to the verifier therefore needs a
reviewer other than the pull request author.

The machine account `@extrasunafraid184` is a code owner for every protected
path, so it can supply that approval once a human has read the diff.

## Reviewing a protected-path change

The `protected-paths` gate reads the review list when the job runs, and GitHub
keeps every check run for a commit. So a protected-path pull request needs one
re-run after the approval:

1. Wait for the first `protected-paths` run. It fails: no approval exists yet.
2. Approve from the machine account:
   `GH_TOKEN=$(gh auth token -u extrasunafraid184) gh pr review N --approve`
3. Re-run the failed job: `gh run rerun RUN_ID --failed`. The gate now sees the
   approval and passes.

The pull request is then mergeable. Approving without step 3 leaves two check
runs named `protected-paths` (one failed, one that never ran), and the required
check stays unsatisfied.

Do not subscribe `verifier.yml` to `pull_request_review` as a shortcut. It was
tried and removed: the review-triggered run creates a duplicate
`protected-paths` check run on the same commit that can sit in `in_progress`
and block the pull request with every visible check green.
