# PlotForge V4.2 — Cinematic dataset engineering

AI-assisted implementation. Research pilot only; no generative model has been fine-tuned. This patch is independent of V4.1.2 and does not change existing engines, trained classifiers, or annotations.

## Sources and terms

- CMU Movie Summary Corpus: https://www.cs.cmu.edu/~ark/personas/ — 42,306 plot summaries from the 2012 English Wikipedia snapshot and Freebase metadata. The corpus page and README specify Creative Commons Attribution-ShareAlike. Cite David Bamman, Brendan O'Connor, and Noah A. Smith, *Learning Latent Personas of Film Characters*, ACL 2013. Preserve attribution, source IDs and applicable share-alike terms. Individual source article histories and underlying film rights may matter. The archived source text and a current Wikipedia article may differ.
- MovieLens 32M: https://grouplens.org/datasets/movielens/32m/ ; license/README: https://files.grouplens.org/datasets/movielens/ml-32m-README.html. Research use only without commercial permission. Cite F. Maxwell Harper and Joseph A. Konstan (2015), *The MovieLens Datasets: History and Context*, DOI 10.1145/2827872. Do not imply endorsement. Retain applicable terms on redistribution, including transformed data. Assess license and API data terms before sending corpus text to a provider or releasing a model or dataset. No raw third-party corpus is included in this patch.

## 1. Install

From the existing `plotforge_starter` project, unzip the patch and run `python -m unittest discover -s tests`. No new dependencies; extraction uses the existing OpenAI package. Offline selection/export/review use the standard library. Use Python 3.10+.

## 2. Download locally (no API requests)

```bash
mkdir -p data/v42_sources
curl -fL https://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz -o data/v42_sources/MovieSummaries.tar.gz
curl -fL https://files.grouplens.org/datasets/movielens/ml-32m.zip -o data/v42_sources/ml-32m.zip
tar -xzf data/v42_sources/MovieSummaries.tar.gz -C data/v42_sources
unzip -o data/v42_sources/ml-32m.zip -d data/v42_sources
```

If a download URL fails, visit the official pages above, download the archives manually, and extract them. Check the extracted directories; `--cmu` must point to the directory containing `movie.metadata.tsv` and `plot_summaries.txt` (plain or `.gz`), `--movielens` to the directory containing `movies.csv` and `ratings.csv` (`links.csv` optional). MovieLens 32M is about 239 MB compressed; allow several GB of free disk space. The full ratings CSV is streamed; no pandas needed.

## 3. Select 200 film candidates (no API requests)

```bash
python -m plotforge.cinematic_dataset select \
  --cmu data/v42_sources/MovieSummaries \
  --movielens data/v42_sources/ml-32m \
  --count 200 --min-votes 100 --min-rating 3.5 \
  --output datasets/v42/manifest.json
```

Conservative join: normalized title + exact release year; ambiguous keys are discarded. Excludes documentaries, missing genres and summaries shorter than 50 words. Exact normalized summary duplicates removed. Uses vote-smoothed mean rating `(sum + 350)/(n+100)` for ranking within each primary genre bucket; cycles buckets in a fixed order. Primary genre is first matching genre in configured priority order (Horror, Thriller, Comedy, Crime, Sci-Fi, Fantasy, Drama, Mystery, Romance, Adventure, Action, Animation, War, Western, Musical, Film-Noir); this is a heuristic, not a genre-balanced sample of all cinema. Ratings screen audience reception, not premise quality. CMU predates modern releases; exact title/year joins miss some international films, alternate titles and inconsistent dates. Inspect manifest before extraction. Requested count is an upper bound, not a guarantee of available matches.

Split is deterministic hash 80/10/10 by normalized title group. Identical normalized titles share a split (including same-title remakes); different-title franchise/remake relationships require a manual JSON mapping via `--groups`, e.g. `{"12345":"franchise-X","67890":"franchise-X"}` with real CMU IDs. Specify all known titles in a family. Split counts are approximate, not guaranteed, and small splits can be empty. Group assignments must be frozen before extraction. Exact summary deduplication and lexical near-duplicate checks do not prevent all semantic leakage. Pretraining exposure to films is unknown.

## 4. Extract a 20-film pilot

After checking source and API terms:

```bash
python -m plotforge.cinematic_dataset extract \
  --manifest datasets/v42/manifest.json \
  --cache datasets/v42/extraction.json \
  --max-calls 20 --total-cap 220 --ack-source-terms
```

One successful LLM call per film, producing a broad premise (15–65 words), abstract foundation (10–55 words), actual conflict, creative-strength interpretation, and self-reported grounded flag. No invented endings, required supernatural mechanics or new plot generation. The LLM's grounded flag is NOT independent verification. Validate JSON and length. Failed responses are logged with usage where available and retried only on later invocations. Successful records are never regenerated for the same manifest/model/prompt. Per-invocation and cumulative attempted-call caps; cap can be explicitly raised by the user. A crash may leave an attempted event counted without a result. Run a single process per cache, not concurrent writers. API errors are logged and can consume the budget; inspect first pilot before scaling. The live API has not been tested in this environment.

Use the same command to continue extraction after checking pilot records; `--max-calls 200` can process the remaining films within the cumulative cap. To change model, prompt or manifest, use a new cache. For 2,000+ films use a fresh manifest/cache with an explicitly chosen cap; do not silently merge different protocols.

## 5. Human source/quality review

```bash
python -m plotforge.cinematic_dataset review \
  --manifest datasets/v42/manifest.json --cache datasets/v42/extraction.json \
  --output datasets/v42/review_pilot.csv
```

Open the CSV locally. Review each film's premise against its source (manifest summary, linked Wikipedia article, your own viewing where appropriate). Assess whether the idea is genuinely compelling independently of execution. Set `decision` to `accept` or `reject`; blank remains pending. Edit the four representation fields if necessary; note corrections in `notes`. Leave IDs and extraction hash unchanged. Do not accept merely because the film is acclaimed. Do not add formulaic plot devices or endings absent from the source. The review command refuses to overwrite existing decisions. After expanding extraction, create a new review filename and carry forward decisions by film ID and extraction hash; no automatic review merge in this version.

```bash
python -m plotforge.cinematic_dataset export \
  --manifest datasets/v42/manifest.json --cache datasets/v42/extraction.json \
  --review datasets/v42/review_pilot.csv --output datasets/v42/sft_pilot
```

Default requires explicit acceptance and grounded extraction. `--allow-unreviewed` exists for diagnostic exports only; these must not be presented as human-verified training data. The output contains premise and foundation chat-format JSONL files for train/validation/test, a separate per-film provenance JSONL with row hashes and line mappings, and `report.json`. The two tasks are separate to allow an SFT ablation. No title, film ID or original source plot in the chat prompt. Targets describe source-derived ideas, not claimed original generation. Transfer from description prompts to original ideation must be evaluated later. Trigram Jaccard >=0.8 duplicates excluded within each representation, with test then validation priority; semantically similar films still need audit. Keep full provenance privately and apply license obligations before sharing. Do not treat film-derived premise outputs as human preference positives merely because they were accepted for extraction fidelity/quality. No fine-tuning occurs here.

## 6. Preference-data preparation (no API)

Use your existing V3.3 human labels:

```bash
python -m plotforge.cinematic_dataset preferences \
  --input preferences/v33_quality.json --output datasets/v42/auxiliary_concept_pairs.jsonl
```

Same-rater, same-brief, accepted vs rejected original **full concept** representations only. Film references excluded, neutrals excluded, contradictory labels excluded. These are inferred preference pairs, not direct judgments; repeated positive items are correlated. Split by exact brief; all rows in a brief stay together. Existing pilot: 126 pairs, six distinct positives, 42 distinct negatives, all in train under this hash; insufficient for independent held-out DPO evaluation. Do not mix these with broad-premise training rows without new human validation.

Prepare a separate broad-premise review:

```bash
python -m plotforge.cinematic_dataset premise-review \
  --runs runs/v41_horror.json runs/v412_horror.json \
  --output datasets/v42/broad_review.csv
```

The 24 ideas are shuffled, selection/agent metadata hidden. Rate **underlying potential** 1–5: 1 strongly reject; 2 weak; 3 uncertain; 4 promising; 5 strongly promising. Reason optional. One CSV per rater; never change IDs, premise or brief. Film-like concepts are not automatically positives. Export:

```bash
python -m plotforge.cinematic_dataset premise-pairs \
  --review datasets/v42/broad_review.csv --output datasets/v42/broad_dpo
```

Pairs only between 4/5 and 1/2 from the same brief; 3/blank excluded. Separate train/validation/test files and pair provenance. One current brief cannot establish generalization. Collect additional diverse briefs and original positive candidates before DPO. No model is trained in this version.

## 7. Verification

Full reconstructed project suite passed 104 tests, including eight new tests for V4.2. Tested normalized matching, grouping, schema validation, cumulative caps/resume, failed attempt accounting, review gate, duplicate exclusion, auxiliary preferences, and broad-premise review/pair export. Existing tests emitted SQLite ResourceWarnings but passed. Real V3.3 labels produced 126 auxiliary pairs; actual V4.1 and V4.1.2 horror files yielded 24 unlabeled broad premises. The corpus downloads failed due to network/DNS restrictions in the execution environment. No real CMU/MovieLens join or live extraction was executed; 200-film manifest and extracted dataset remain to be generated locally. No training results claimed. No new dependencies installed.
