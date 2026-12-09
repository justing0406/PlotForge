# PlotForge V3.4A — offline quality study

AI-generated implementation. Requires V3.3 and Python dependencies in requirements-v34a.txt. No API calls. Does not modify the annotation database or generation pipeline.

```bash
python -m pip install -r requirements-v34a.txt
python -m unittest discover -s tests
python -m plotforge.quality_study --input preferences/v33_quality.json --output experiments/v34a/results.json
```

The input is the V3.3 quality export, not a run log. If there are multiple participants, specify `--rater` to conduct an individual experiment. The study uses only explicit 1/2 (negative) or 4/5 (positive) ratings of generated concepts. Rating 3 and film references are excluded. It rejects missing features, inconsistent embedding dimensions, cross-genre briefs, duplicate ratings, and single-class training folds. It assumes consistent embedding model identity, which the export does not record. Human tags, source metadata, and human ratings are not predictor inputs (ratings are targets).

Models: fold-local majority prevalence, fixed weighted critic (threshold 0.8), L2 logistic regression using existing 5 rating/length features, 16 fixed random-projection embedding features, and their combination. All learned features standardized using training fold only. C=1 and balanced class weights, with threshold 0.5; scores are not calibrated probabilities. Projection uses existing V3.1 implementation (seed 314). No hyperparameter tuning because there are only two positive-bearing genres. The critic threshold is a provisional operating point; ranking metrics avoid this threshold choice.

Leave-one-genre-out evaluation keeps all candidates of a genre, including related briefs, together. All five models use the same held-out items. Pooled metrics include confusion counts, accuracy, balanced accuracy, precision, recall, average precision and ROC-AUC. Single-class fold metrics that require both classes are null; within-genre means use mixed-class folds only. Pooled ranking compares scores across distinct fold models and should be interpreted cautiously. In particular, majority prevalence varies with which genre is held out. There is no independent test set, and the existing data informed the experiment design. No statistical significance or population-level generalization is claimed.

Output includes input SHA256, library versions, fold metrics, out-of-fold item IDs and scores, and three full-data exploratory model parameter sets. Full-data fits are not used for evaluation. Keep results private if linked to private annotations. No automated live filtering or model selection is implemented.

Actual pilot: 116 ratings, 16 film references excluded, 7 original uncertain excluded; 93 original decisive labels, 6 positive and 87 negative. 8 outer folds, only dark comedy and psychological thriller contain positives. A held-out psychological thriller fold trains on only 2 positives. Rating model finds 4/6 with 11 false positives, combined finds 2/6 with 8 false positives, semantic finds 1/6 with 14 false positives. Critic finds 0/6 with 16 false positives at 0.8. Results in separate v34a_results.json. Tested with scikit-learn 1.8.0 and Python environment's NumPy; 63 unit tests passed (6 new). Existing tests emit non-fatal unclosed SQLite ResourceWarnings. No new API requests.

Next: collect independent original concepts from new briefs, especially positive examples spanning more genres; freeze models and thresholds before evaluation. V3.4B will add consistent structural features and film-reference features, and test transfer with vs without film references on identical original-only evaluation populations. Do not treat a model trained on this pilot as a proven quality gate.
