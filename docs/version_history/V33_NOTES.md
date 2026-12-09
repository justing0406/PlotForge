# V3.3 — Film-grounded creative learning

AI-generated implementation and editorial film reference summaries. No human labels invented. Existing V3.2 data and identifiers are preserved. Apply patch from project root.

## Reference corpus
`data/film_references.json` includes 16 original analytical summaries across eight working genre categories. Each record contains title, year, six concept fields, transferable technique, verification status and source URL when checked. Five records have partial premise/metadata verification against Criterion pages; eleven remain unverified editorial drafts. Endings and structural interpretations are not fully independently verified. Genre categories are analytical assignments, not authoritative metadata. Feature films are represented as short concept cards, so ratings do not directly measure the finished films. The corpus is a small pilot, not a comprehensive or licensed screenplay corpus.

Prepare without API calls:
```
python -m plotforge.filmstudy references
python -m plotforge.annotate --level concept --mode quality --runs datasets/v33_references/*.json
```
Titles and provenance are not displayed; the text may be recognizable. Mark `recognized existing film` where applicable. References start without AI features; no label is inferred. If needed later, `python -m plotforge.filmstudy references --featurize --max-calls 32` adds ratings and embeddings without changing existing IDs. Do not treat film references as the independent test set for original generation; keep source-stratified reports and evaluate transfer on fresh original concepts. Do not include source type or recognition tags as predictive features. Existing quality model can use prepared reference data once featurized, but mixed-source training is exploratory and confounded by representation differences.

## Controlled generation pilot
```
python -m plotforge.filmstudy experiment --genres 'psychological thriller' 'dark comedy' --count 3 --max-calls 36
python -m plotforge.annotate --level concept --mode quality --runs datasets/v33_experiment/*.json
```
Six arms: baseline (same V3.1 prompt template), character, situation, consequence, structure, constraint. Same brief and model per arm, same six-field schema, rating prompt and embedding model. Three candidates per arm per genre = 36. All candidates retained; no winner-only sampling. Structure receives only a seeded genre-matched abstract technique; no film title or synopsis. Nonbaseline arms also receive shared concrete-incentive guidance, so contrasts to baseline test a combined prompt change, not an isolated causal effect of the named strategy. Technique choice fixed by brief ID; no guarantee of novelty or non-imitation. `--brief-count` is number of brief variants per genre (1–5). Request cap counts generation, ratings, embeddings and retries, not money. Resume using identical arguments; stages checkpoint separately. Change output directory for incompatible configurations. No live API test performed.

## Analysis
```
python -m plotforge.filmstudy report --runs datasets/v33_experiment/*.json
python -m plotforge.quality export --runs datasets/v31/*.json datasets/v33_references/*.json datasets/v33_experiment/*.json --output preferences/v33_quality.json
```
Report uses explicit ratings only, grouped by source, strategy and genre; includes count, mean, accepted (4–5), uncertain (3), rejected (1–2), acceptance rate and tag counts. Optionally pass `--rater` for personal data. The annotation interface hides strategy and source metadata; reference wording differs and recognition is possible. Keep records private. Do not pool references with experimental originals when computing generation acceptance rates. Pilot n=3 per arm per genre, descriptive only; follow with more independent briefs and participants, prespecified metrics and independent test. No automatic quality filtering or learned generation integration is introduced here.
