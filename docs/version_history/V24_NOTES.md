# PlotForge V2.4 — narrative trajectory search

AI-authored implementation; review and attribute before submission. Requires V2.3 and the V2.2.1 hotfix. Earlier methods are unchanged.

`--method trajectory` retrieves techniques before fresh premise generation, then retrieves per premise before generating alternative trajectories. Replay mode skips fresh premise generation and only passes the old logline and central mechanism, not old goals, conflicts, escalation or endings. Loglines may still imply a direction. This is a matched-premise comparison, NOT an identical-concept or isolated RAG ablation.

Defaults: 3 fresh premises, 8 trajectories per premise, one developed per premise. A trajectory specifies goal, opposition, turn, consequence and ending. The ranker sees the premise and evaluates dramatic potential, originality, coherence, brief fit. Weighted scores: .35/.30/.25/.10; these are provisional. MMR uses the existing embedding algorithm, independently within each premise. With one retained trajectory, MMR has no effect; set `--trajectory-keep 2` or higher to investigate it. `--no-mmr` switches to quality-only selection. Exact duplicate rows and malformed schemas are rejected with at most three calls. No semantic uniqueness guarantee.

Compact plans retain the V2.2 graph schema and deterministic validator. Short field lengths are prompt targets, not hard limits. Only structural repair is performed, not semantic plan review. `--plan-repairs` bounds repairs (default one); `--no-compact-plan` skips planning. The final three critics and ranking remain unchanged; quality gate only checks fatal flags, not absolute artistic merit. Invalid candidate responses are logged and skipped; transport errors can still abort the run. No checkpoint/resume. No human preference training yet.

`--no-retrieval` disables all technique retrieval (trajectory embeddings still used). `--retrieval-mode`, `--retrieval-k`, `--no-rerank`, `--index-cache`, `--technique-data` retain V2.3 meanings. `--premise-count` is ignored on replay. `--trajectory-count` 2–12, `--trajectory-keep` 1–count. `--concept-count`, `--keep`, `--no-tropes` do not control trajectory mode. No new dependencies.

Logs: premises, trajectory_pools (all alternatives, ratings, embeddings, selection trace and diversity), planning_traces, retrieval_traces, errors, archive, winner, status. Compare total and per-stage tokens and blind preference. Replay with three premises, default keep=1: 21 LLM calls absent retries/repairs, 18 without compact plans, plus embedding requests; actual token use must be measured. Fresh mode adds one LLM call. Compare with V2.3 using same brief/model; multiple changes mean the experiment measures a combined intervention. For isolated comparisons use a saved pool for offline MMR analysis; no trajectory pool replay flag yet. Use new output paths. Preserve prior logs.

Tests use mock responses, not live API. Dataset remains the same 20 pilot technique cards.
