# V4.9 — Cinematic recombination (AI-assisted implementation)

Purpose: small final development pilot and reusable generation component for the eventual application. No new training, extraction calls, or dataset downloads. Uses the existing V3.3 `data/film_references.json` (16 AI-authored analytical records, partly verified; not a statistically sampled or success-filtered corpus). This is not the 460-film V4.4.1 dataset; the latter is not required. No film scores or rights claims are inferred. Keep the source provenance and original project attribution.

## Run from the project root

```bash
python -m plotforge.recombine49 run --dry-run --output runs/v49.json
python -m plotforge.recombine49 run --max-calls 4 --output runs/v49.json
python -m plotforge.recombine49 run --max-calls 8 --output runs/v49.json
python -m plotforge.recombine49 measure --run runs/v49.json --output experiments/v49/metrics.json
python -m plotforge.recombine49 rate --run runs/v49.json --output experiments/v49/blind
python -m plotforge.recombine49 report --run runs/v49.json --review experiments/v49/blind/review.csv --key experiments/v49/blind/private_key.json --metrics experiments/v49/metrics.json --output experiments/v49/results.json
```

`rate` is optional terminal-based human review. It saves after each choice and resumes when invoked again. Choose A or B for the premise you'd prefer to develop, tie if both are comparably promising, neither if neither is worth developing. Enter skips; q quits. Do not inspect private key or run output before judging. Alternative: use `blind` instead of `rate` to create CSV and private key, edit choice column and export CSV, then use report. Report works without `--metrics` if no embedding run. Missing or incomplete pairs are not human rejections. Source/model labels are hidden from the review; stylistic cues can still reveal condition. One evaluator, six pairs, no statistical generalization.

## Design

Three genres (psychological thriller, psychological horror, crime thriller), two matched slots each, two conditions, same pinned mini snapshot, none reasoning, 4096 output cap, 50–120 word soft target. Each recombined job receives an exact-genre anchor and adjacent-genre donor; fallback is another genre if no unused adjacent pair. Seeded random ordering, balanced donor exposure within genre, anchor rotation, distinct pairs within each genre. Source IDs, reference snapshot and prompt hash saved. Generator sees mechanism/conflict/technique only; no titles, full synopsis or ending are supplied. Source-specific elements may still remain in device fields. Transformation instruction asks for new situations, not verbatim reproduction. This tests a bundled retrieval-plus-transformation intervention, not isolated retrieval or model capability. Different input-token costs. No live API validation was performed. No automated ranking or rejection. Interrupted calls are preserved and require a separate run, not silent retries.

`measure` uses one embedding call over completed premises and the same library references for both arms. Computes within-brief pairwise cosine distance and each premise's maximum library similarity; recombined arm also records maximum similarity to its retrieved pair. A heuristic 0.85 threshold flags possible resemblance, not a calibrated detector or originality certification. Embedding input costs reported separately. No additional critic calls.

For final app integration, import `library`, `sample_devices`, `make_prompt`, `generate` from `plotforge.recombine49`. The latter accepts an injected API callable matching context45.api_call; results include status, model and usage. No UI or automatic development integration in this patch. Existing V4.8 development workflow remains unchanged. Custom run: `python -m plotforge.recombine49 run --genre 'psychological thriller' --brief 'Generate an original psychological thriller.' --count 2 --output runs/v49_custom.json`. Custom genre must exist in the reference library. Use separate outputs for different configurations. No new dependencies. The existing historical tests and new tests were run offline with mocked API calls.

## Evaluation and submission

Report decisive wins, ties, neither, completion, latency, tokens, semantic distance and similarity. Six choices are a descriptive pilot; don't claim creative superiority or source originality. Reuse the existing RAG, embeddings, and experiment documentation for rubric evidence. Record this file in ATTRIBUTION.md as AI-assisted code, and retain actual user ratings separately from AI judgments. Prioritize V5 web app, setup, documentation, deployment and videos rather than scaling this pilot.
