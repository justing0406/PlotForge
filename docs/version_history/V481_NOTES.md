# V4.8.1 — Creative freedom

Adds `plotforge.freedom481`, leaving V4.8 unchanged. No dependencies beyond the existing project. AI-assisted code and prompt design; human proposed the six open genres. No API calls made during implementation.

## Discovery

```
python -m plotforge.freedom481 run --dry-run --output runs/v481_open.json
python -m plotforge.freedom481 run --max-calls 6 --output runs/v481_open.json
python -m plotforge.freedom481 run --max-calls 30 --output runs/v481_open.json
python -m plotforge.freedom481 blind --run runs/v481_open.json --output experiments/v481/blind
```

Six genres, two independent requests each from pinned mini/no reasoning, full/no reasoning, full/medium reasoning. All receive identical simple genre request and minimal output instructions. Flexible length default, no developed ending requested. `--length fixed` instead requests 25–65 words; use a new output for changed configuration. Each request capped at 4096 output tokens by default. No ranking, RAG or filtering except excluding incomplete/empty or wrong-model outputs from review; all attempts preserved. `--mode custom --genre 'crime thriller' --brief 'Generate a gripping crime thriller.'` runs the same three sources for one custom brief.

## Matched specificity ablation

```
python -m plotforge.freedom481 run --mode matched --control-run runs/v48_search.json --dry-run --output runs/v481_matched.json
python -m plotforge.freedom481 run --mode matched --control-run runs/v48_search.json --max-calls 8 --output runs/v481_matched.json
python -m plotforge.freedom481 run --mode matched --control-run runs/v48_search.json --max-calls 40 --output runs/v481_matched.json
python -m plotforge.freedom481 blind --run runs/v481_matched.json --control-run runs/v48_search.json --output experiments/v481/matched_blind
```

Retains historical V4.8 source bundles, count, budget, and exact system prompts and output suffix. Only replaces user brief with `Generate an original {genre} film idea.` Historical control is hashed and checked. 48 new requests for original six briefs × two sources × four slots. Blind export combines both runs (up to 96 ideas), with common genre-only evaluation criteria to avoid revealing prompt treatment. Review both sets anew, ideally with an independent evaluator; historical ratings need not be completed first. This tests prompt specificity, not the effect of removing system-level creative context or length restrictions. Reused historical samples are not contemporaneous; no independent test set claim.

## Review

Open review.csv in Numbers; fill creative_potential (1–5, fractional allowed), optional originality and genre_fit, feedback. Keep rating_source human for your own ratings, ai for AI ratings; do not edit text, genre or ID. File > Export To > CSV, save review_completed.csv in the blind directory (or use absolute path). Example:

```
python -m plotforge.freedom481 report --run runs/v481_open.json --review experiments/v481/blind/review_completed.csv --key experiments/v481/blind/private_key.json --output experiments/v481/results.json
```

For matched mode use matched run and matched_blind paths and add `--control-run runs/v48_search.json`. Reports group-level completion, mean ratings, observed acceptances, best-of-N, hit@N for fully observed pools, duplicate counts, usage, paired best-rating differences for matched mode. Missing human ratings are not negatives; AI ratings excluded. Exact duplicates are lexical; semantic diversity not yet computed by this runner. V4.8 selection/development remains available for V4.8 runs; no direct compatibility of new run schema with those commands is claimed. No automatic selection until evidence supports it.

Resume with identical options and output path; completed, failed or incomplete attempts are not silently retried. Interrupted `started` events require a separate new run to avoid ambiguous duplicate charges. All live API behavior remains unverified. Discovery simultaneously changes genre mix, system instructions and requested length, so its results cannot isolate specificity. The matched experiment addresses that limitation. Default budgets and two samples per source are initial design choices. Six new offline tests; full reconstructed suite 167 passing.
