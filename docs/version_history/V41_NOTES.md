# PlotForge V4.1 — Autonomous Creative Director

AI-assisted implementation. New standalone module `plotforge.director`; no changes to V4.0, the annotation database, or fitted models. Design based on the user's original Memory Motel conversation and negative V4 pilot. The transcript is not distributed: the four abstract behavioral examples in `director.py` are paraphrases, not verbatim training data. The goal is to replicate creative interventions, not copy the story. 

## Setup
Install the patch over V4.0. Use the existing environment (including V3.4A requirements), and configure `OPENAI_API_KEY` in your own shell. Run `python -m unittest discover -s tests`. Do not commit keys, private labels, or raw requests containing private creative material.

```bash
python -m plotforge.director --genre 'psychological horror' \
  --brief 'An original unsettling short film that develops dread through an ordinary situation. Restrained dialogue, visual storytelling, believable behavior and an earned ending.' \
  --inspirations 'Eternal Sunshine of the Spotless Mind' 'Being John Malkovich' 'Dog Day Afternoon' \
  --rounds 4 --output runs/v41_horror.json --max-calls 60
```

Defaults: 12 broad premises, maximum 8 revision attempts, minimum 2 attempts, patience 3 consecutive nonaccepted revisions. `--rounds 4` is recommended for initial smoke runs. Genre choices match dataset.py. The optional `--inspirations` accepts title strings as context, not verified plot descriptions. The existing 20 technique cards are an AI-authored pilot corpus, not verified scholarship. Lexical BM25 retrieval with redundancy reranking is used by default (no API costs); `--no-retrieval` disables it. The director may request one specialist per round (logic, taste, trajectory or inspiration). They are targeted LLM calls, not the full V2 graph validator or trajectory search. `--no-examples` removes transcript-derived behavioral examples for ablation. Use a new output path for any changed setting other than `--max-calls`.

## Flow
1. A: direct short-film plot responding to the original brief and film titles.
2. C: brainstorm broad ideas (logline and core mechanism), director selects one for potential, proposes partial story, writer fills gaps.
3. Director gives concrete creative feedback plus proposed updated notebook and optional specialist. Writer revises the current parent. Independent-role judge compares drafts in both presentation orders; child replaces parent only if both comparisons favor it. Identical drafts, ties, neither, disagreement and invalid child outputs preserve parent. Each rejected direction is retained across attempts. Proposed preserve/rules/questions are committed only on child acceptance (or when director stops); these are LLM-maintained statements, not verified world state. Director sees current plot, selected premise, notebook and prior feedback decisions each round. All full drafts, rejected proposals, specialist advice and raw model turns remain in the log.
4. B: conventional critique/rewrite baseline starts from A's exact draft and consumes the same number of successful LLM requests as C including C's setup and comparison overhead. B counts A's initial request(s) toward its total. Odd budget ends with a single self-revision. B accepts valid-length rewrites without comparative gating. Both arms enforce 250–400 words; invalid B rewrites consume budget and preserve the previous draft. This is request-matched, not token/time/cost matched. In particular optional embedding calls in C and failed API attempts are not matched.
5. Final A/B/C outputs are in `archive` (exact duplicates deduplicated); all intermediate C drafts are in `drafts`. `arm_plot_ids` maps labels to archive IDs. `request_ranges` records half-open successful-request indices for A, C and B_extra; B standalone uses A plus B_extra. `attempts` logs attempted API calls with usage/time/status; successful response records are in `requests`. No hidden model rationale is requested; judge explanations are output text.

## Learned ranking option
`--ranker experiments/v34b/results.json` loads the frozen original-only combined model. Broad ideas lack the features the model was trained on, so each is first expanded into a six-field concept proxy and scored with exactly the V3.4B rubric and embedding model. The top proxy selects the original broad premise, not the expansion. This is exploratory; proxy generation may distort premise potential, and no premise-level classifier has been trained. The default uses a director's qualitative selection. A future dataset should independently label broad premise potential and parent-versus-child improvement; never train on final test judgments.

## Request budget and resume
With 4 rounds, no specialists, no retries, no early stop: C uses 4 setup + 4*4 = 20 LLM requests. A uses one, B includes A and uses 19 extra, so 40 total actual requests (A shared with B). Eight rounds under the same assumptions: 72 actual requests. One specialist adds two actual LLM requests across C and B. Invalid outputs may add retries, and early stopping or duplicates reduce requests. Optional proxy ranking adds additional requests. `--max-calls` is an attempted-request cap per invocation, not a monetary cap. Exact successful request replay is persistent in the output JSON. Resume with identical command; configuration changes require another path. An invalid structured response after three attempts fails the run; a failed child/compare keeps its parent. For failed API calls, retry the same command once the underlying issue is resolved. Do not edit logs. No concurrent processes should share an output file.

## Pilot evaluation
Run three fresh briefs with different genres; start with 4 rounds each. Evaluate A/B/C final plots using a separate DB:

```bash
python -m plotforge.annotate --level plot --mode pair --runs runs/v41_*.json --db preferences/v41_pilot.sqlite3
python -m plotforge.multilevel export --level plot --runs runs/v41_*.json --db preferences/v41_pilot.sqlite3 --output preferences/v41_pilot.json
```

Up to 9 distinct comparisons across 3 briefs. Evaluate all; include written reasons. Do not treat these as final independent testing. Review notebook history and parent/child decisions even when the final plot is preferred. The existing plot annotation UI samples final outputs, not intermediate revisions; separate revision-pair annotation is future work. A vs C tests the entire architecture; B vs C controls total successful LLM request count but not compute; A vs B tests conventional revision. For a stricter causal test use a shared initial premise and identical initial draft (future experiment), and freeze selection policy before independent evaluation. 

## Verification and limitations
81 unit tests passed, including 7 new offline tests for acceptance, rejection, early stop and specialist routing, malformed child length, budget replay, schema validation, optional proxy ranking and annotation compatibility. Existing SQLite resource warnings are nonfatal. The actual uploaded V3.4B result artifact loaded successfully (29 weights, 1536 embedding dimensions). Live API generation was not run; mock stories are test fixtures and not creative results. Director and writer use the same model with different instructions; their judgments are correlated. Order-swapping reduces position effects, not shared aesthetic bias. Notebook constraints are prompt-based, not mechanically enforced; parent retention guards against the judge's detected regressions, not human-perceived regressions. No independent human quality improvement has yet been demonstrated. No new supervised model was trained.
