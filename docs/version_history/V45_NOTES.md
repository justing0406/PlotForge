# V4.5 — Context and creative reasoning

Install into the existing repository. No GPU, new packages or modifications to old modules. New entry point `python -m plotforge.context45`. AI-assisted implementation; record this in ATTRIBUTION.md. Context and examples are newly authored summaries of project preferences and illustrative contrasts, not verbatim historical dialogue or human-approved examples.

## Controlled pilot
Four nested arms: base (minimal independent-film role), context (creative preference summary), examples (context plus illustrative contrasts), counterfactual (examples plus instructions to consider alternatives and challenge the mechanism). One independent Responses API call per sample, same visible response instructions, output token cap, model, and optional reasoning effort across arms. Actual reasoning is not observable; the counterfactual intervention tests prompting, not internal cognition. No reranking, response filtering, or retries. Baseline is a new matched minimal prompt, not replay of historical pipeline. Context length and token consumption differ. Models can be crossed with all arms via `--models MODEL_A MODEL_B`. Default model is PLOTFORGE_MODEL or gpt-5.4-mini. Optional `--effort` must be supported by all models; omitted by default. Model ID returned by API and usage are recorded. API sampling is not seeded; only job ordering and review randomization are seeded. Model comparison is optional, not executed.

`data/v45_development_briefs.json` is a copy of the existing V4.4 development prompts, NOT final test prompts. Pilot 6 briefs x 4 arms x 1 sample = 24 API calls. Start with 4 calls, then use identical command with `--max-calls 20` to resume. `--dry-run` prints plan without network access. `--budget 4096` caps generated tokens including reasoning, not input tokens. Request cap is per invocation; each planned job attempted at most once even after interruption or errors (use a new output path for a fresh experiment). Failed and interrupted attempts are recorded; incomplete responses are retained, not retried. Review missingness before interpreting results. Do not edit the run JSON. Use a fresh output path if changing settings. Avoid simultaneous processes writing to the same file.

```
python -m plotforge.context45 run --max-calls 4 --output runs/v45_ideas.json
python -m plotforge.context45 run --max-calls 20 --output runs/v45_ideas.json
python -m plotforge.context45 blind --run runs/v45_ideas.json --output experiments/v45/ideas_blind
```

Rate creative potential from 1 (no interest) to 5 (strong desire to develop), 4+ accepted. Optional originality and brief_fit 1–5, feedback. Set rating_source=human for your own ratings only. Do not open private_key.json until done. Report currently aggregates primary rating only; supplementary columns are preserved for later analysis. Fractional scores supported. Report excludes AI ratings; missing ratings are not zero. Save separate AI reviews if wanted. One reviewer per CSV. Do not use these pilot ratings as final held-out evidence or treat repeated outputs from one brief as independent.

```
python -m plotforge.context45 report --run runs/v45_ideas.json --review experiments/v45/ideas_blind/review.csv --key experiments/v45/ideas_blind/private_key.json --output experiments/v45/ideas_report.json
```

## Separate leakage experiment (optional)
Use 6 sampled records from existing audit. Verify source terms before transmitting extracted premises. Compare the four prompt conditions on identical source premises and detailed briefs. This does not independently verify source fidelity, does not reproduce original V4.4.1 prompt, and does not include the old abstract brief as a fifth generated arm. Human leakage rating 1 = defining invention is substantially revealed, 0 = not revealed. Separately rate constraint preservation and creative freedom (1–5); vague prompts can have zero leakage but poor preservation. Same review/report mechanism. Do not use human leakage judgments as evidence of independent creativity.

```
python -m plotforge.context45 run --task leakage --input datasets/v441/audit_pilot.csv --max-calls 24 --output runs/v45_leakage.json
python -m plotforge.context45 blind --run runs/v45_leakage.json --output experiments/v45/leakage_blind
```

Seven new offline tests pass with mock calls. No live API requests, full regression suite, or human evaluations were executed during implementation. Longer contexts, potential anchoring on examples, single-rater bias, output-token exhaustion and unequal response lengths are limitations. The pilot is exploratory; use more fresh briefs, multiple independent raters, matched comparisons and uncertainty intervals for a final study.
