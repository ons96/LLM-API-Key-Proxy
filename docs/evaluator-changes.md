# Changing the evaluator

The evaluator answers "did the system improve?". It is only useful if the
question cannot be moved while the answer is being measured (DECISIONS.md D7).
This document is the change process for that question.

## What counts as the evaluator

- `scripts/golden/routing_replay.json` - pinned routing decisions.
- `tests/fixtures/golden_routing.jsonl` - the golden routing corpus.
- `scripts/replay_routing.py`, `scripts/replay_policy.py`,
  `scripts/quality_floor.py`, `scripts/verify.py`,
  `scripts/golden_lock.py` - the code that runs and judges the inputs.
- `tests/` - the contract tests that pin the above.

`scripts/golden/golden.lock.json` holds a SHA-256 for every golden input.
`scripts/golden_lock.py` recomputes those hashes; `scripts/verify.py` runs it
first, so a golden input that changed without its pin changing in the same
commit fails CI.

## Process

1. Open a PR that changes the evaluator and carries the `eval-change` label.
2. If a golden input changed, re-pin it in the same commit:

   ```bash
   python scripts/golden_lock.py --write
   python scripts/golden_lock.py            # verify
   ```

3. Explain in the PR body why the new question is at least as strict as the old
   one: which model decision or corpus entry the current evaluator gets wrong,
   and what a passing result means afterwards. A pin change that only makes a
   failing change pass is a goalpost move and must be rejected.
4. A human approves. Protected paths (`.github/CODEOWNERS`) require a
   code-owner review; `enforce_admins` is on, so an agent cannot merge its own
   evaluator change.

The meta-loop may open step 1 on its own. It may never perform step 4.

## Version

`python scripts/golden_lock.py --version` prints `ev1-<digest>`, a digest over
the pin set. The digest changes exactly when a golden input is re-pinned. Both
scorecard producers (`scripts/meta_loop.py aggregate`, `scripts/replay_policy.py`)
stamp it into their output, so two scorecards are comparable only when they
carry the same `evaluator_version`. A scorecard without one was produced before
the pins existed and cannot be compared with a pinned scorecard.

## Not yet in place

The independent anchor set (20-40 hand-labelled `prompt -> chain` pairs that do
not come from the optimisation corpus) is still open on #1459. Until it exists,
a re-pin is judged only by the review described above.
