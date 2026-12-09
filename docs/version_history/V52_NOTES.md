# V5.2 — source-first cinematic recombination

AI attribution: ChatGPT generated the new application module, pipeline, UI, tests and installation utility in response to the student's observation that independent source sets were being mapped to similar default ideas. Existing V5.1 and the 16,788-film local index are unchanged. Add this note to the final attribution record and disclose any later edits. No new paid generation was performed during implementation.

## Run

From repository root, after installing V5.2:

```bash
python -m unittest discover -s tests
python -m plotforge.app52 --port 8502 --max-calls 60 --ack-source-terms
```

Stop the old server first. Open http://127.0.0.1:8502/. The app remains localhost-only. Review source/API use terms before enabling the catalog. No catalog rebuild is needed. The new mode is the default in app52, with the original V5.1 one-pass mode, direct mode and mixed mode still available. Existing recorded demo is historical V4.9, not V5.2.

## Pipeline

1. Sample the same catalog and fix the source schedule before generation. The user's genre is used for retrieval, but the extraction and combination prompts omit the user brief and explicit genre label (the source content itself may suggest genres).
2. Extract one concrete device and dramatic function per source in one batch request. Check that every source ID appears once and each evidence span is a literal quote in its own 300-word excerpt (whitespace normalized). This validates provenance syntax, not the correctness of the analysis.
3. Combine at least two distinct extracted devices into a new interaction and specify each source transformation. The generator may omit incompatible devices. Validate IDs and commit the structured combination before invention. The combination prompt does not receive the raw summaries or the user brief.
4. Invent a 50–120-word premise from that combination, using the user's brief and genre to shape the result. The length is a target, not a hard constraint. The invention prompt receives the combination, not the source summaries.
5. A separate model request checks the presence of each selected contribution and their interaction; literal supporting quotes must actually appear in the premise. The checker is an unvalidated model judgment, not proof of causal source use, creative merit, or originality. Flagged/unverified premises remain visible for human review. Earlier structural failures stop the candidate, with completed intermediate fields retained. No retries or silent fallback.

Four requests per candidate maximum. The app prechecks the request budget and uses the inherited hard cap for individual calls. An optional embedding/MMR request remains separate. No new model or fine-tuning. The approach does not directly enforce differences across candidates, and may still converge or produce forced combinations. The same model is used for all stages, so the checker is not an independent human evaluator.

## Minimal test without a new rating exercise

Generate two or four science-fiction ideas with Source-first recombination. Expand each creative trace and inspect whether the interaction actually appears in the premise. Export the JSON, which contains device evidence, precommitted combination, judgment, source IDs and stage-tagged usage. For an optional matched comparison, keep the same genre, brief, filters, source count, candidate count and explicit seed and select V5.1 one-pass recombination. This matches sampled sources, not token or call budgets. No claim of superiority until evaluated.

The exported JSON now contains brief literal excerpts of restricted source data; keep it local unless sharing is permitted. Do not publish it indiscriminately. No raw movie catalog included in patch. The earlier submission package's reported V5.1 live session and V4.9 pilot remain historical evidence; do not relabel as V5.2 or imply new measured results. Add V5.2 as a post-evaluation extension in README/EXPERIMENTS/ATTRIBUTION after verifying your live run. The original submission documents and hosted profile are not overwritten.

## Tests

201 tests passed in reconstructed repository, including eight new tests for order and prompt isolation, provenance validation, repeated IDs, failed/absent grounding, budget, direct baseline and HTTP integration. JavaScript syntax checked. The full catalog and live API remain to be exercised on the student's Mac.
