# Folding `ai-workload-router` into this repo (2026-12-12)

Task-board #1487 asks whether anything exists only in `ai-workload-router`. It does
not. This file records the check that shows it, so the stale repo can be frozen
without losing work.

## What was compared

- `ai-workload-router` at `54ba05c` on `feat/model-group-chain-routing`
  (2.1 MB, 13 test modules, 67 test functions, **no git remote**).
- `LLM-API-Key-Proxy/workload-router` at `main` (3.1 MB, 36 test modules,
  372 test functions).

## Method

Top-level functions and classes (plus methods inside classes) were extracted with
`ast` from both trees for the six modules that carry the routing logic, then set
differenced. Symbol names are a coarse filter, so the two named features were
also read by hand in both trees.

## Result 1: no symbol exists only in `ai-workload-router`

| module | ai | canonical | only in ai | only in canonical |
|---|---|---|---|---|
| `router_core.py` | 25 | 26 | 0 | 1 |
| `provider_metadata.py` | 4 | 5 | 0 | 1 |
| `provider_adapter.py` | 21 | 32 | 0 | 11 |
| `router_server.py` | 18 | 18 | 0 | 0 |
| `router_state.py` | 14 | 21 | 0 | 7 |
| `router_config.py` | 2 | 2 | 0 | 0 |

No test module exists only in `ai-workload-router` either:
`comm -23` over the two `tests/*.py` basenames returns nothing.

## Result 2: chain-aware group routing is already here

The ai branch's headline commit is `60c3822 feat: add chain-aware model routing`.
That code is present in this repo, line for line, in `router_core.py`:
`chain_step_penalty_ms`, `chain_group`, `chain_priority`, the `chain_top`,
`chain_top_warm_cache` and `chain_top_cache_below_break_even` plan reasons, and
the cache-savings versus chain-position penalty comparison.

`router_config.py` goes further than the ai branch: `chain_priority` is read from
config entries and validated (`or chain_priority < 1` rejects bad values), and
every built-in deployment declares a `group` plus `chain_priority=1`.

## Result 3: route versus completion telemetry is a different contract, not a gap

The ai branch commit `cc65db6 fix: separate route and completion telemetry`
stopped writing `record_outcome(..., "success")` at route time and moved the
success write after the completion returned.

This repo never writes a local success at route time, so there is nothing to move:

- the chat path writes `state.record(...)` once, after a stream returns or a
  completion is built (route record, not an outcome);
- provider failures are written by `record_provider_failure`, which calls
  `record_outcome(session_id, deployment, "operational_failure", error_class)`;
- success is reported by the client through `/v1/outcome`, alongside the graded
  `attempt_id` / `verdict` / `grade` channel.

The ai branch records success inline because it has no client feedback channel.
That is a narrower design, not a missing feature.

## Conclusion

Nothing needs porting. Step 1 and step 2 of #1487 are done and step 3 (a frozen
pointer README) is applied inside `ai-workload-router` itself.

Step 4, deleting the stale VPS canary files, stays gated on #1484: the canonical
sidecar has to be live first.

## Reproduce

```bash
cd ~/CodingProjects
python3 - <<'PY'
import ast, pathlib
for f in ["router_core.py","provider_metadata.py","provider_adapter.py",
          "router_server.py","router_state.py","router_config.py"]:
    def syms(p):
        out=set()
        for n in ast.parse(pathlib.Path(p).read_text()).body:
            if isinstance(n,(ast.FunctionDef,ast.AsyncFunctionDef)): out.add(n.name)
            elif isinstance(n,ast.ClassDef):
                out.add(n.name)
                out |= {f"{n.name}.{m.name}" for m in n.body
                        if isinstance(m,(ast.FunctionDef,ast.AsyncFunctionDef))}
        return out
    a=syms(f"ai-workload-router/{f}"); b=syms(f"LLM-API-Key-Proxy/workload-router/{f}")
    print(f, "only_in_ai=", sorted(a-b))
PY
```
