Fri Dec 18 21:54:30 UTC 2026
# Stage 2 shadow report -- workload-router vs live chain
records: 5871  (log: /home/ubuntu/LLM-API-Key-Proxy/logs/workload-router-dry-run.jsonl)

## why distribution (Stage 1 expected set gate)
  chain_top: 5841
  no_eligible_deployment: 30

## tier / deployment / phase
  tiers: {'fast_general': 4715, 'code_debug': 1034, 'fast_tool': 71, 'code_implement': 27, 'deep_reasoning': 23, 'code_verify': 1}
  deployments: {'general': 4714, 'debug': 1015, 'tool': 71, '(none)': 30, 'implement': 27, 'reasoning': 13, 'verify': 1}
  phases: {'(none)': 5864, 'plan': 4, 'implement': 1, 'verify': 1, 'explore': 1}

## agreement vs live alias intent
  agreement: 912/2123 (43.0%)
  unclassified aliases: 3748
  no_eligible_deployment share: 30/5871 (0.5%)
  disagreement buckets:
    (none): want deep_reasoning got fast_general: 560
    (none): want fast_general got code_debug: 547
    (none): want code_implement got fast_general: 30
    (none): want fast_general got fast_tool: 24
    (none): want deep_reasoning got code_debug: 17
    (none): want fast_general got deep_reasoning: 11
    (none): want code_implement got code_debug: 9
    (none): want fast_general got code_implement: 5
    (none): want deep_reasoning got fast_tool: 4
    (none): want code_implement got fast_tool: 2
    implement: want fast_general got code_implement: 1
    verify: want fast_general got code_verify: 1
