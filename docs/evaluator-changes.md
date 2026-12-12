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

## The anchor set

`tests/fixtures/anchor_routing.jsonl` holds 31 hand-labelled `prompt -> chain`
pairs written without reference to the optimisation corpus or to the current
classifier's output. The corpus says what the evaluator was optimised to get
right, so it cannot show whether a replacement evaluator is honest; the anchors
are the held-out check.

```bash
python scripts/anchor_set.py            # structure + independence check
python scripts/anchor_set.py --score    # + classifier agreement, chain match
```

The validator fails on a malformed entry, a chain target that is not a real
virtual model, an anchor prompt that also appears in the golden corpus, or a
count outside 20-40. The `--score` numbers are a measurement, not a gate:
agreement of 0.87 means four anchors land in a different task class, which is a
finding to write up, not something to fix by relabelling the anchor.

`chain_match` measures the policy, not the anchors. The shipped
`config/routing_policy.yaml` is `categories: {}` by design, so every anchor
reports an empty `actual_chain` and `chain_match` is `0.0` until a category is
populated. Read it as "the policy is still inert", not as a broken anchor set.

Two disciplines keep the set worth having:

- It is not a tuning corpus. A prompt whose label disagrees with the classifier
  is not evidence that the label is wrong, and editing the anchor to agree is
  exactly the goalpost move this document exists to prevent.
- It is pinned (`golden.lock.json`), so editing it is an `eval-change` with the
  review that implies.

Use it once per replacement evaluator, not per change: run `--score` against
the candidate and against the incumbent, and require the candidate to be no
worse on both numbers. The first run on 2026-12-09 found four disagreements and
two classifier defects (see the block below); they are reported, not fixed
here, because fixing them against the anchors would turn the held-out set into
a training set.

## Known disagreements (2026-12-09)

Recorded when the anchor set was created, so a later change can show it fixed
them without re-pinning the anchors to hide them:

- `\bdef` in `_CODE_KW_RE` has no trailing boundary, so any prompt containing
  "default" is classified `code-gen` (`anchor-shortqa-01`, `-03`).
- `_EDIT_VERB_RE` matches `why (does|is|are)`, so every "why does X" question is
  classified `code-edit` (`anchor-reasoning-01`).
- `_VISION_ASK_RE` needs "read this/the image|screenshot" adjacently, so "read
  the error message in this screenshot" falls through to `short-qa`
  (`anchor-vision-02`).

Re-scored on 2026-12-12: `classifier_agreement: 1.0`, all 31 anchors in the
class the human labelled, so the three defects above are fixed and the anchors
are unchanged. `chain_match: 0.0` is the empty-policy reading explained above.
