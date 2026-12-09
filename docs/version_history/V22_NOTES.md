# V2.2: Structured causal narrative planning

AI-generated code by ChatGPT; review and document your own modifications in ATTRIBUTION.md.

## Installation
Apply this patch over V2.1, after committing prior changes. No new packages.
`python -m unittest discover -s tests` (17 tests, all offline).

## Design
`planned` uses the unchanged V2.1 concept generation, scoring and MMR logic, factored into `concept_pool`. It creates a structured plan per selected concept, validates graph references and chronology, obtains a semantic review with at most three prioritized issues, and optionally repairs the plan. Valid parents survive inferior revisions. The selected plan is rendered as prose and reviewed by the original final critics. A candidate with no structurally valid plan is not rendered. If all fail, output has status `no_valid_plan`, null plot/winner, and a failed gate.

Graph chronology is separate from presentation order. The single-root earlier-dependency constraint ensures declared reachability and acyclicity. Rules, characters, climax and tracked setup/payoff references are checked. The 5–9 beat range, single root, three-issue cap, severity-first plan ranking, and one default repair are provisional engineering choices. The representation is not a universal model of film causality; semantic checks remain probabilistic. The validator cannot prove causal truth, detect undeclared rules or guarantee that final prose follows the plan. The final critic ranking and fatal-flag gate are deliberately retained for comparability; `winner_plan_has_critical_issue` separately exposes unresolved critical plan criticism. This is not a new absolute quality gate.

## Experiments
`--method planned --plan-repairs 1` enables one repair per concept, at most. `--plan-repairs 0` disables repair while retaining planning and semantic review. `--replay-pool runs/v21_new_brief.json` reuses the original selected IDs and concept pool, skips generation/scoring/embedding calls, and requires the same brief. Pool-related CLI flags are ignored in replay; `replay_source_config` records the original config. Use the same model and final critics as the source run. Compare with its archived V2.1 drafts, not just the winning plot. Repeated runs are needed to account for stochastic outputs. Replay isolates the planning-plus-repair bundle from concept selection, not individual prompt effects. For total end-to-end token comparisons, add the original pool generation/scoring/embedding usage or run a fresh pipeline. With three valid plans and all critics, expect 18–24 LLM calls for replay (21–27 for fresh default configuration), fewer if invalid plans are skipped. No live API calls were performed during implementation.

## Logs
`planning_traces` stores each attempt, plan, structural errors, semantic review; `selected_plan_attempts` maps concept IDs to retained attempts; `structural_pass_count`, `winner_plan_has_critical_issue`, `status`, and original final review fields summarize outcomes. Raw model calls are retained by CLI even if an API/semantic JSON parsing error terminates a run. Such errors are not silently treated as valid judgments. Use new output paths to avoid overwriting V2.1 results.
