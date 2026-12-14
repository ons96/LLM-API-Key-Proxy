# Agent autonomy policy (2026-12-14)

Purpose: say when an agent may act alone, and when it must ask.
Rule of thumb: **act when the action is recommended, safe and reversible;
ask when it is a decision, not an approval.**

## 1. Default: act

Do the work without asking when ALL of these are true:

1. **Recommended.** It is the best option you can find, not just one option.
2. **Safe.** No data loss, no secret exposed, no security weakened.
3. **Reversible.** One revert, one config change, or one restore undoes it.
4. **Free.** No paid call, no paid service, no guessed credit.
5. **In scope.** This repo and its feature/work branches, or a docs-only change.
6. **Checked.** You ran the smallest useful check and say what you ran.

## 2. Stop and ask

Ask before anything that is:

1. **Hard to undo.** Force-push, delete a branch or file you did not make,
   rewrite history, drop data.
2. **Outward-facing in a new way.** Merge to `main`, deploy, cut traffic over,
   publish a release, open a PR or an issue.
3. **Money or quota.** Paid API calls, credits, plans, upgrades.
4. **Credentials.** Create, rotate, copy, commit or print a real key.
5. **Production.** VPS config, service restart, `RetryTimes`, channel keys,
   stream overrides, 2FA.
6. **Someone else's data or scope.** Another person's account, a repo you were
   not given, private files outside the project.
7. **A claim.** "Production ready", "fixed", "faster" without evidence.
8. **An owner decision.** Architecture, pricing, legal, licensing, canonical
   alias, held models. These are in the handoff under "Owner decisions".

## 3. Approval vs decision

- **Approval**: "may I do X?" If X passes section 1, you do not need it.
- **Decision**: "A or B?" Always ask. Give 2 to 3 options, one line each, and
  say which you recommend.

## 4. Report every action you take alone

Keep it to three lines:

1. What changed, and where (commit, sha, or path).
2. How to undo it, in one line.
3. What you checked, and what you did not check.

## 5. This repo's specifics

- Feature/work branches: act. `main`: ask (it has the deploy trigger and is
  protected).
- Docs, tests, config comments: act.
- Live provider calls or quota spend: ask.
- Other repos: a docs-only pointer commit is reversible; you may do it, then
  give the revert line.
- Anything under "STOP AND ASK" in `HANDOFF-FREEBUFF-2026-12-14.md`: always ask.
