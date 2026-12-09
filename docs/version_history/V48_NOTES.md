# PlotForge V4.8 — heterogeneous creative search

AI-assisted implementation. Extends V4.7 without overwriting prior modules, checkpoints, data or adapters. This is an experimental CLI, not a deployed final application. No GPU or new packages beyond the previous PlotForge setup. The default search uses existing Responses API integration; selection uses the embeddings endpoint. Optional historical-ranker and development paths import existing modules (including the previously installed NumPy/scikit-learn stack). No API credentials or private ratings are included in the patch.

## Research design

The preceding V4.7 human pilot suggested complementary strengths between the mini minimal prompt and full-model context + medium reasoning conditions. That pilot used one evaluator and six briefs; do not treat it as proof of complementarity. V4.8 tests the *generator bundles*, not model size alone.

For each brief, generate N candidates from pinned `gpt-5.4-mini-2026-03-17` (minimal V4.5 instructions, `none` effort) and N candidates from pinned `gpt-5.4-2026-03-05` (V4.5 creative context, `medium` effort). Both use the unchanged 25–65-word premise instruction, 4096 max output tokens by default, one candidate per request, no examples and no revision or critique in generation. The default six briefs are `dev44-07` through `dev44-12`, not the first six used in V4.5–4.7. They are development briefs, not a final held-out benchmark. No API seed or temperature is asserted; the local seed fixes scheduling, IDs, and pool membership, not generated content.

Controls, frozen before generation:

* mini: all N mini slots.
* full: all N full slots.
* mixed: even-index slots of each generator (N/2 each), interleaved in a deterministic brief-dependent order.

With N=4 and six briefs, 48 unique generation requests yield three overlapping 24-slot sets (four candidates per brief per pool). These are paired within-brief comparisons. Do not count reused outputs as additional calls or independent samples. All pools have equal attempted candidate count and maximum output cap per candidate; actual tokens, latency, model-specific dollar costs and completion may differ. The optional `--token-budget` report additionally performs fixed-prefix replay under a common *observed* token ceiling per brief. This is descriptive, not prospective budget enforcement, and is not a dollar-cost match. The mixed pool has no independent generation overhead. Selection runs on the shared union (eight candidates per brief by default), so selection overhead is measured for the experiment as a whole; do not mistake the selected items' attributed generation cost for the full system cost.

## Quick start

From your existing repository, after unpacking the patch and activating the venv:

```bash
python -m unittest discover -s tests
python -m plotforge.ensemble48 run --dry-run --output runs/v48_search.json
python -m plotforge.ensemble48 run --max-calls 8 --output runs/v48_search.json
# Continue only if the first block looks healthy:
python -m plotforge.ensemble48 run --max-calls 40 --output runs/v48_search.json
```

Generation saves an attempted event before each request and a completed response afterward. Incomplete responses, errors, interrupted attempts and mismatched returned snapshots are retained and are never silently reissued or included as eligible ideas. If a request raises an API error, the process stops; repeating the command continues with the next unattempted slot. A run is immutable with respect to configuration; use a new path if deliberately changing a setting. `--max-calls` is a cap on new requests per invocation. Do not run concurrent processes against the same checkpoint. The local random seed does not guarantee deterministic model outputs.

Optional custom brief: `python -m plotforge.ensemble48 run --brief 'A contained psychological horror short about...' --genre 'psychological horror' --count 4 --max-calls 8 --output runs/v48_custom.json`. For an independent one-brief pilot use `--brief-count 1` and a separate path; do not change the count or offset on an existing checkpoint. `--count` means candidates **per generator**, and must be even (2–16). `--offset` defaults to 6.

## Candidate selection and ranking ablations

```bash
python -m plotforge.ensemble48 select \
  --run runs/v48_search.json \
  --keep 2 --weight 0.65 --max-calls 12 \
  --output experiments/v48/selection.json
```

Requires all planned generation slots to have been attempted. Only nonempty completed results from the requested pinned snapshot enter scoring. Length compliance is reported rather than filtering results. One blinded batch scoring request and one embedding request per brief with eligible candidates: at most 12 calls for six briefs. The new critic scores intrigue, originality, dramatic potential and brief fit with weights 0.4/0.3/0.2/0.1, respectively. Weights are a design choice informed by prior failure analysis; they have not been calibrated. Scores are **AI proxy judgments**, not human preferences. Exact text is embedded using `text-embedding-3-small`. Existing V2.1 `select_mmr` and `diversity` functions are reused. For each fixed pool, compare a prespecified first-k control, quality top-k, and MMR at k=2. MMR penalizes cosine similarity while preserving high quality. It cannot guarantee genuine conceptual diversity or originality.

The selection cache records raw API returns, payload hashes, usage and validation status. Rerunning the same command resumes only previously unattempted requests. Malformed or incomplete selection responses are not silently replaced or treated as scores. Affected briefs remain partial; to explicitly retry, use a separate selection path. Never change the generation run after generating the review key or selection checkpoint. Selection may complete for fewer briefs if calls fail. No silent automatic fallback.

### Optional frozen learned ranker

To evaluate the earlier V3.4B learned quality model, use this **instead** of the preceding select command (or use a new output if already run). It requires the original artifact at the specified path, which must have compatible feature configuration and original-only model. Optional modes are supported; default is `combined`.

```bash
python -m plotforge.ensemble48 select \
  --run runs/v48_search.json \
  --keep 2 --weight 0.65 --max-calls 30 \
  --legacy-ranker experiments/v34b/results.json \
  --output experiments/v48/selection_legacy.json
```

This makes at most five requests per brief: the two default requests plus literal six-field conversion, legacy structural scoring and legacy-format embeddings. The conversion enforces literal substrings or `[Not specified in premise]`; it never fabricates an ending. The entire original premise becomes the logline. The legacy model uses its existing training-time feature names, model configuration, projection and weights via `learned_engine.load_ranker`, `features`, `structural_study.predict`. It is deliberately **out of distribution**: training inputs included a full six-field concept and often an ending, while these are broad premises. An extractive mapping does not make these inputs equivalent. The feature-extraction model alias from the old artifact may also have drifted. No retraining or calibration is performed. Legacy ranks are compared on the same candidate pool and exact-text MMR vectors as the new critic; no automatic rejection based on its scores. If this optional path is invalid or incomplete, the critic path can still be complete. The old learned ranker is not asserted to generalize.

## Human review and reporting

Generate the review before inspecting candidates or scores:

```bash
python -m plotforge.ensemble48 blind \
  --run runs/v48_search.json --output experiments/v48/blind
open experiments/v48/blind/review.csv
```

Each eligible generated candidate appears once, in randomized order; labels and selection membership are hidden. Keep `private_key.json` away from the evaluator. The CSV uses `creative_potential`, `originality`, `brief_fit` (1–5, fractions allowed), optional `feedback` and `rating_source` (preset `human` for direct human annotation; change to `ai` if AI annotated; do not type scores into this column). Primary rating is creative potential: 1 uninteresting, 2 weak, 3 has potential but needs substantial work, 4 worth developing, 5 exceptional. Rate the underlying idea, not polished wording alone. Do not ask AI to complete human labels. Export back to CSV after editing in Numbers. Missing ratings remain missing; failed generation slots are misses for pool hit rate. Ratings have self-reported provenance and cannot be independently authenticated. A single rater and six development briefs do not establish generalization.

```bash
python -m plotforge.ensemble48 report \
  --run runs/v48_search.json \
  --selection experiments/v48/selection.json \
  --review experiments/v48/blind/review.csv \
  --key experiments/v48/blind/private_key.json \
  --token-budget 4096 \
  --output experiments/v48/results.json
```

If using the optional learned ranker, replace the selection file with `selection_legacy.json`. You can run report without a review for objective usage/completion diagnostics, or without selection for the raw pool experiment. Reports include:

* best-of-N creative potential (per-brief maximum, mean across fully observed briefs with a completed candidate);
* hit@N: at least one human score >=4 in the pool, failures count as misses and incompletely rated pools are not assumed misses;
* first-k, quality-top-k and MMR shortlist best-of-k/hit@k and retention of an accepted idea when one exists in the entire pool;
* paired mixed versus single-source best-score deltas, wins/ties/losses and hit-rate differences, within-brief Spearman correlation of AI rank scores with human ratings;
* completion counts, exact normalized-text duplicates, cosine distance, length compliance, input/output/reasoning usage, unknown-usage counts and cumulative latency;
* optional fixed-prefix generation-token replay under the same ceiling for each arm. Shortlists are not replayed under the token ceiling; replay uses no quality-dependent skip.

Best-of-N is an oracle opportunity metric using human labels, not a claim that the automatic ranker can identify the best idea. Evaluate the shortlist results to make that claim. Use fresh briefs and independent human evaluators for final validation. No significance tests are asserted for this small pilot. Results report the primary creative-potential rating; originality/brief-fit values are validated and retained in the CSV for secondary analysis. All AI-labeled rows are excluded from human metrics. Missing usage is explicitly counted. Timing sums request durations; not measured end-to-end wall-clock speed.

## Human-selected development (after review)

```bash
python -m plotforge.ensemble48 show \
  --run runs/v48_search.json --selection experiments/v48/selection.json \
  --pool mixed --method mmr
```

Use `--ranker legacy` with the optional selection cache, or omit `--selection` to see every eligible idea in a fixed pool. Choose any candidate, not necessarily the automated winner. For a specific candidate ID:

```bash
python -m plotforge.ensemble48 develop \
  --run runs/v48_search.json --candidate-id REPLACE_WITH_ID \
  --direction 'Keep the premise; favor visual storytelling.' \
  --max-calls 3 --output runs/v48_development.json
```

This is a bounded handoff reusing V4.1 creative director/writer policies, **not** a call to the full V4.1.2 autonomous loop. Director proposes a partial story and questions, writer produces a complete plot (350–500 words target, no forced length retries), director offers concrete criticism. Full model, medium/none/medium effort, default 8192 output cap per stage. All stages are preserved. Failed stages stop the pipeline; no silent retry or automatic approval. Partial runs can resume remaining stages only after completed stages. Human feedback can then create a separate revision:

```bash
python -m plotforge.ensemble48 revise \
  --development runs/v48_development.json \
  --feedback 'Keep the main idea; remove the unnecessary second rule.' \
  --output runs/v48_revision.json
```

The original draft is preserved, and `human_approved` remains false; no model judges its own improvement. The revision endpoint is a single request, not an online learner. Further feedback/revision cycles, UI integration and independent evaluation remain future work.

## Testing and limitations

12 new unit tests cover fixed pools, resume and config mismatch, incomplete/snapshot mismatch, missing ratings, MMR diversity, selection budgets and invalid data, blind human-vs-AI annotations and tamper checks, fixed-prefix replay/rank correlation, literal legacy proxy and ranker integration, and human-directed development. The existing V3.4B original-only combined model artifact was independently loaded in the reconstructed repository (1536-dimensional embedding space). Tests simulate API responses; no live paid calls or new model training were performed in building this patch. The first eight-call pilot tests real API compatibility. No DPO or unverified creative improvement is claimed.
