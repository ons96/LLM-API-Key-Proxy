# Approvals: who may say yes

The repository has one gate that a machine cannot satisfy on its own:
`protected-paths` (`.github/workflows/verifier.yml` ->
`scripts/check_protected_paths.py`). A change to any path listed in
`.github/CODEOWNERS` needs an approving review whose author is not the pull
request's author and is not a bot.

## The two accounts

`.github/CODEOWNERS` names `@ons96` and `@extrasunafraid184`, and both are
logged in on the development machine. That makes the gate reachable for a
single maintainer: a pull request opened by one account can be approved by the
other.

It also means the gate proves less than it looks like it proves. One person
controls both logins, so "a human approved" really means "the person who owns
this repository decided". What the gate does still guarantee, and what it was
built for, is that a single-identity agent cannot rewrite the evaluator, its
tests or the workflows and then merge the result itself.

## The rule for agents

- An agent does not switch accounts to approve a pull request it opened, and
  does not treat "the maintainer said the change is fine" as standing
  permission to do so. That permission is granted per pull request, in words,
  and it is recorded in the pull request comment.
- An agent does not merge a protected-path pull request that has no approval.
  If a check cannot be satisfied, it reports that instead of working around it.
- Every agent-made approval says in its body who authorised it and what was
  reviewed. An approval that reads like an independent review, when it was not
  one, is worse than no approval.

## What to check before approving

1. `verifier` is green on the head commit, not on an earlier one.
2. The diff does not weaken a test, add a skip, or change a golden input.
3. Golden pin changes state which model decision moved and why.
4. The pull request targets `main`. A pull request aimed at any other branch
   never triggers the Verifier, so it reports no checks at all and can look
   mergeable with no evidence behind it. `pr-review.yml` now fails such a pull
   request outright.
