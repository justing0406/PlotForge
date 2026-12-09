# PlotForge V4.4.1 — abstract-brief supervision

A targeted dataset update on top of V4.4. Install by overlaying the patch on the existing `plotforge_starter` checkout. Only `generative44.py` is modified (adds the `abstract` arm); the V4.4 extraction module and legacy caches are untouched. No dependency changes. Run `python -m unittest discover -s tests` (137 offline tests passed in the author environment, including 11 new tests). The original 30-row V4.4 audit CSV passed the old extraction schema; the complete 2,000-film manifest and V4.4 cache were not available for a live integration test. No paid API requests or GPU training performed here.

## A. Reuse the first 30 extracted targets

Activate the existing virtual environment and configure your usual `OPENAI_API_KEY` and `PLOTFORGE_MODEL` locally. Review applicable dataset/API terms before using the acknowledgement flag. Do NOT regenerate the manifest or overwrite the legacy extraction cache. New cache records are tied to the full manifest, complete legacy cache, prompt hashes and model name. Never modify the legacy cache after beginning a V4.4.1 run. If one of these changes, start a new V4.4.1 cache (retain old one).

```bash
python -m plotforge.cinematic441 run \
  --manifest datasets/v44/manifest.json \
  --legacy-cache datasets/v44/extraction.json \
  --cache datasets/v441/cache.json \
  --film-limit 30 --batch-size 4 --max-calls 10 --total-cap 1200 \
  --ack-source-terms
```

If all first 30 films were successfully extracted in V4.4, this makes only abstraction/assessment calls, ideally 8 requests. The `--film-limit` restricts processing to the first N films in manifest order, not a request budget. The new cache stores only new extractions and new reviews. Each review is bound to a hash of its unchanged extraction target. The full original manifest remains necessary for later export. `--max-calls` is the cap per invocation, `--total-cap` the cumulative NEW request cap; prior legacy requests are counted separately in reports. The new cap includes failed and interrupted attempts. Cache writes are atomic, but the workflow is single-process: do not run two extractors against the same cache concurrently.

```bash
python -m plotforge.cinematic441 audit \
  --manifest datasets/v44/manifest.json \
  --legacy-cache datasets/v44/extraction.json \
  --cache datasets/v441/cache.json \
  --output datasets/v441/audit_pilot.csv \
  --ack-source-terms
```

Upload the new CSV for inspection before scaling. The audit includes original targets, specific and abstract briefs, three 0–2 quality scores, model leakage flags, lexical screen flags, rationale, and export eligibility. It reports missing films separately. New API usage is summed only from responses reporting token usage; failed requests can have unknown usage. All judgments are weak LLM supervision, not human ratings. All output paths refuse overwrite. Use a new audit filename after an additional run.

## B. What the screening actually does

The abstraction prompt asks for genre plus creative constraints on tone, relationships, theme, structure, or dramatic experience. It instructs the model to omit the actual premise mechanism, central situation, profession, identifying objects, named characters, title, ending, and other clues that would give the invention away. An independent request from the extraction step rates the unchanged premise on (1) concrete situation, (2) dramatic engine and (3) distinctive construction. Each dimension is 0 (weak), 1 (partial), or 2 (strong). Default export requires grounded=true, quality total >=4/6, every dimension >=1, and no abstraction leakage flags. `--min-quality 0` is a sensitivity option that disables the quality threshold but not grounding or leakage screening. Default quality filtering is an editorial design choice, not a calibrated criterion. The original `distinctive` flag is preserved for audit and not used as a new quality label.

Leakage screening flags the review model's `reveals_solution`, normalized multiword title overlap, and exact normalized 5-word phrase overlap between abstract brief and target/kernel. These are conservative, weak checks with false positives and false negatives. A one-word title is not screened. They cannot detect all paraphrases, semantic leakage, memorization, or character names. Human inspection remains important. Excluded examples remain in the cache; they are not silently deleted. Screening does not certify movie originality or source fidelity. Reviews do not see film titles or audience ratings, but a model can still recognize films from plot text. The extraction source and review model/prompt provenance are recorded.

## C. Scaling, after the pilot is approved

Repeat the `run` command without `--film-limit`, using e.g. `--max-calls 100 --batch-size 4 --total-cap 1200`. Each request processes up to 4 films. For new films the pipeline uses one extraction batch and a separate abstraction/quality batch. It handles per-record validation and saves valid responses from partially malformed batches; a duplicate, missing or invalid ID is not accepted. Failed IDs are retried on a later invocation, not repeatedly within the same invocation. Three consecutive batches without accepted records stop the run. A completely malformed JSON batch is not salvageable. If output is truncated, reduce `--batch-size` (1–8 allowed). New extraction outputs use the same schema as V4.4; they are produced by a batch prompt, so their distribution may differ from single-film extraction. Use audit results to inspect that potential confound.

For 2,000 films, 30 previously extracted and batch size 4: ideal total new calls = ceil(30/4) + 2*ceil(1970/4) = 994, including the initial 8 reviews; additional attempts may be needed. Compared with per-film extraction and separate review (3,970 requests), this reduces request overhead, not necessarily billable tokens. The capped request count is not a cost cap; full input/output token usage must be measured. Batch requests include multiple source summaries. If source/API terms prohibit this use, do not run. No exact billing estimate or live model compatibility has been verified.

## D. Matched SFT export

After inspecting the complete audit:

```bash
python -m plotforge.cinematic441 prepare \
  --manifest datasets/v44/manifest.json \
  --legacy-cache datasets/v44/extraction.json \
  --cache datasets/v441/cache.json \
  --output datasets/v441/sft \
  --ack-source-terms
```

Nine JSONL files (three arms x train/validation/test) plus provenance and report hashes. `generic` uses primary genre only, `aligned` preserves the specific V4.4 brief, `abstract` uses new constraints without deliberately giving away the creative solution. All three share the same film-derived task suffix, target text, included films, split, and order; the generic prompt wording is updated versus V4.4. Exact normalized duplicate detection checks kernel/premise/foundation; holdout rows are preferred when duplicate targets occur across splits. Known family leakage checks inherited from V4.4 are still heuristic. The export refuses an empty train, validation or test split. It allows a partial corpus; check report counts before starting training. Provenance includes all retained representations, not raw summaries. `report.json` includes checksums validated by the existing trainer.

The common suffix explicitly asks for an existing film premise. This is film-derived SFT, not original-invention supervision. All three arms must be evaluated on identical original generation prompts with a base 7B control. Cross-arm losses aren't the primary creativity metric. The original V4.3/V4.4 diagnostic briefs have already been seen; reserve independent final evaluation prompts. The abstract arm remains reverse-engineered from an existing film and could encourage retrieval rather than invention. Training quality filters may select toward the reviewer model's preferences; report counts and inspect rejected examples. Semantic deduplication and originality evaluation remain outstanding.

## E. GPU training (later)

The only trainer change is to add `abstract` to the allowed SFT arms; existing generic/aligned/DPO behavior is preserved. Use the V4.4 GPU setup and requirements, same pinned base revision and quantization, and three fresh output directories, e.g.:

```bash
python -m plotforge.generative44 train \
  --data datasets/v441/sft --arm abstract \
  --revision YOUR_MODEL_COMMIT_SHA --output experiments/v441/abstract
```

Repeat with `generic` and `aligned` for controlled comparison; base generation and blind evaluation use `generative44` unchanged. No live CUDA/QLoRA/DPO testing in this patch. DPO still requires independently collected positive original human preference examples; the quality-review labels in this patch are not eligible DPO supervision. No creative-transformation data is created.
