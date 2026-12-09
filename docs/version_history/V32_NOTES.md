# V3.2 — Absolute concept quality learning
AI-generated patch; document this contribution in ATTRIBUTION.md.

Install over V3.1; no dependencies added. Stop the local server before installation. Existing `judgments` table is unchanged. New `quality` table in the same SQLite file stores individual 1–5 ratings, optional tags and comments; one rating per participant and concept. Use the same participant code to resume. Back up the database before installation (with server stopped). Keep databases and exports private.

## Commands
```
python -m unittest discover -s tests
python -m plotforge.annotate --level concept --mode quality --runs datasets/v31/*.json
python -m plotforge.quality stats --runs datasets/v31/*.json
python -m plotforge.quality export --runs datasets/v31/*.json --output preferences/quality_pilot.json
```
Optional `--rater CODE` on stats/export/train restricts to one participant. Pairwise mode remains default. Quality mode shows each concept once per rater, balances genres, hides AI ratings, and permits optional positive and negative feedback tags. It intentionally re-shows concepts previously compared in pairs to obtain explicit absolute judgments.

## Label semantics
Neither => two inferred negatives, deduplicated by participant and concept. A/B and ties are not absolute labels. Explicit 1–2 = negative; 4–5 = positive; 3 = uncertain (excluded, overrides inferred rejection). Explicit ratings take precedence. No synthetic positives. Feedback tags are stored for analysis, not model inputs (unavailable for unseen stories).

## Model
Regularized logistic regression with intercept, five existing rating/length features, optional 16 seeded projection features (`--semantic`). Training uses existing gradient descent; the intercept is also regularized. Fixed seed 42, whole brief splits; no concept crosses splits under current content IDs. Minimum 30 binary observations, five labeled briefs, both classes in each split; these are engineering safeguards, not power guarantees. Select L2 penalty by validation log loss, refit train+validation, evaluate test. Reports accuracy, balanced accuracy, precision, recall, log loss, and test-set oracle majority accuracy (descriptive only, not deployable baseline). No automated threshold optimization; default .5. Scores are model estimates, not calibrated probabilities. No model trained on real labels yet.
```
python -m plotforge.quality train --runs datasets/v31/*.json --output preferences/quality_model.json
python -m plotforge.quality train --semantic --runs datasets/v31/*.json --output preferences/quality_semantic.json
python -m plotforge.quality rank --runs datasets/v31/*.json --model preferences/quality_model.json --output preferences/quality_ranked.json
```
Use training only after enough diverse positive and negative judgments. Do not repeatedly inspect test results to choose configurations. Existing pilot is for development, not independent final evaluation. Classifier operates offline; no live filtering or regeneration integration yet. Positive-example dataset and alternative generation strategies deferred to V3.3.

## Verification
53 offline tests passed, including five new tests. Temporary reconstruction from actual pilot export yielded 64 items, 47 distinct negative participant/item observations, zero positive observations. Training was blocked as intended. Browser not end-to-end tested; no API calls made.
