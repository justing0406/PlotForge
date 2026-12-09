# V3: Human preference collection and ranking
AI-generated patch; review and record assistance in ATTRIBUTION.md. Apply over V2.4.1.

## Start
`python -m plotforge.annotate --runs runs/v241_corporate.json runs/v241_motel.json`
Open http://127.0.0.1:8501. Stop with Ctrl+C. Local only; not a production or public survey. Use unique pseudonymous participant codes. Do not collect identifiable details. Confirm course/institution requirements before recruiting; keep raw labels private and do not commit the SQLite database or exports containing comments. Back up securely. Codes are not authentication. Consent screen is basic, not institutional approval.

## Data
`python -m plotforge.preferences stats --runs runs/v241_corporate.json runs/v241_motel.json`
48 trajectories, six premise groups, two briefs, 168 unordered pairs. Randomized A/B order, least-rated pairs prioritized, one response per unordered pair per participant. Ties and neither saved separately, excluded from binary training. Optional reasons are saved, not model features. Stable content hashes prevent accidental collision across runs. Use the same immutable run files for training. Conflicting ratings for identical text are rejected. Export with `python -m plotforge.preferences export --runs ... --output preferences/export.json`.

## Training
Collect more briefs before training. Minimum guard: five briefs and 30 decisive labels; this is a software floor, not sufficient scientific evidence. Prefer 20+ development briefs and hundreds of labels. `python -m plotforge.preferences train --runs runs/v241_*.json runs/dev_*.json --output preferences/model.json` (only use glob patterns matching actual files).
The model learns a linear utility using four normalized LLM ratings and log word count. Pairwise differences, zero intercept, L2 penalty, gradient descent. RMS feature scaling fit on training only. Four regularization strengths selected by validation log loss, refit on train+validation, test once. Group by exact brief text; manually ensure paraphrases/related briefs share a split before serious evaluation. Test metrics conditional on decisive judgments; accuracy gives half credit for score ties. No statistical significance claims; multiple judgments per participant and premise are correlated. Keep final blind full-plot evaluation separate. Do not repeatedly tune against test results. No trained model is included. Embeddings are not used in V3's first ranker to avoid high-dimensional overfitting. This is a pooled model, not automatically personalized; use separate databases for individual taste versus group preferences.

## Integration
Add `--preference-model preferences/model.json` to a trajectory CLI run. Default remains original LLM ranking. Model utility is mapped through sigmoid for MMR; this is a ranking score, not calibrated absolute story quality. Both learned and LLM scores logged. Existing critic and final plot selection unchanged. Exact `setsups` typo normalized only if `setups` absent; no semantic graph repair changes. Prior versions preserved otherwise. Embedding calls still occur even for keep=1; not optimized in this patch.

## Validation
41 unit tests pass on assembled V2.4.1 + V3. Actual uploaded logs imported successfully, no labels fabricated, no live generation tested. Local app uses Python standard library; no new dependencies. Run `python -m unittest discover -s tests`.
