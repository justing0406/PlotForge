# Experimental results and limitations

## Evaluation protocol
Development research, not an independent benchmark. Human creative potential (1–5, ≥4 worth developing) is the primary absolute measure where available; relative A/B preference is a separate endpoint. Use missing labels as missing, never rejected. Distinguish human ratings from AI critic scores. Mean within-genre cosine distance is a semantic proxy for diversity; maximum source cosine is a resemblance screen. Report completion, API tokens and cumulative latency as computational metrics. Historical experiments use different briefs, output lengths and models; do not pool or interpret chronological means as controlled improvements.

## V4.9 — direct versus cinematic recombination
Same pinned mini model, no reasoning, same three genre requests, two independent pairs per genre, target 50–120 words; source context is the intervention. Randomized anonymous pairs, one student evaluator. Direct won 1, recombined won 5, ties 0, neither 0. Relative preference does not establish absolute acceptance. Exact two-sided binomial p=0.21875 under independent fair-coin assumption; independence questionable.

| Metric | Direct | Recombined |
|---|---:|---:|
| Generated/eligible | 6/6 | 6/6 |
| Human wins | 1 | 5 |
| Within-genre mean cosine distance (3 pairs) | .2794 | .4351 |
| Mean max library similarity | .4925 | .5365 |
| Source flags (threshold .85) | 0 | 0 |
| Generation tokens | 1,043 | 2,127 |
| Generation seconds | 10.915 | 10.097 |
| Mean words | 95.5 | 97.17 |

The 55.7% relative distance increase accompanies a positive preference signal. Additional embedding batch: 2,016 tokens, 2.381 seconds. Total 5,186 tokens, 23.393 seconds. No strong statistical conclusion. Library: 16 AI-authored, partly verified cards, no film-success cutoff. V5.1 is a different method; not a quality validation of scale.

![Preferences](docs/figures/v49_preference.png)
![Diversity](docs/figures/v49_diversity.png)

Qualitative: direct psychological-thriller samples both rely on grief-stricken audio restorers and predictive recordings. Recombined samples move toward conflicting witness accounts and a repeating hearing. Crime-thriller direct samples both use forensic accountants and corruption; a recombined sample instead places a translator's mistaken accusation at the center of the conflict. One recombined horror premise lost to its direct counterpart. Recombination can still produce contrived devices or recognizable borrowed mechanics.

Evidence: `experiments/evidence/v49_run.json`, `v49_results.json`. To reproduce with paid requests: `python -m plotforge.recombine49 run --max-calls 12 --output runs/v49_reproduction.json`, then `measure`, `rate`, `report` as described in V49_NOTES.md. Do not substitute new outputs for historical results.

## V3.4A/B — learned human preference and feature ablation
V3.4A original concepts, 93 binary labels, 6 positive, 87 negative. Leave-one-genre-out; C=1, class-balanced logistic regression; fixed 16-dimensional random projection and fold-local normalization. Pooled ROC AUC: ratings .875, semantic .582, combined .835, legacy critic .313. Combined AP .337 versus ratings .290; combined within-genre AP .592 versus .428. Metrics reveal different strengths; a high accuracy from predicting majority negatives would be misleading. Only mixed-label genres contribute within-genre ranking metrics; pooled fold scores may not be comparable.

![Preference prediction](docs/figures/v34a_auc.png)

V3.4B original-only, recognition-excluded reference variant report. Two independent methodological switches: include/exclude semantic projection and include/exclude structural features while keeping ratings block, training folds, regularization and test examples fixed.

| Feature configuration | Balanced accuracy | ROC AUC | AP | Mean within-genre AP |
|---|---:|---:|---:|---:|
| ratings | 0.658 | 0.782 | 0.237 | 0.323 |
| ratings_semantic | 0.710 | 0.770 | 0.234 | 0.395 |
| ratings_structural | 0.652 | 0.751 | 0.236 | 0.351 |
| combined | 0.693 | 0.785 | 0.383 | 0.649 |

The full combined representation does not dominate every metric. Six positives across two genres and one evaluator make the result exploratory. Film-derived reference labels are a separate transfer experiment; source recognition may bias results. Later V4.8 legacy-ranker proxy extraction failed on four of six briefs (not literal excerpts). This motivates leaving the historical ranker out of V5.1 live selection. Evidence: `experiments/evidence/v34a_results.json`, `v34b_unrecognized_results.json`, V34A_NOTES.md and V34B_NOTES.md. Private original labels and feature cache are included for offline reproduction. Both studies were rerun during the submission audit (NumPy 2.3.5, scikit-learn 1.8.0), with maximum absolute difference 0.0 for the four compared ranking/classification metrics; see `offline_replay_verification.json`. This is computational reproducibility, not an independent human evaluation.

## V4.3 / V4.4.1 — supervised adaptation
The 1.5B model uses 188 weakly supervised film records (157/15/16) across kernel/premise/foundation representation arms, grouped by recognized film family using a nominal 80/10/10 hash split. The 7B abstract arm uses 460 eligible weakly supervised records (362/45/53); exact split counts differ from nominal hash allocation because of filtering. Only the abstract training log is in this bundle for the 7B model. No DPO result. The known-family split reduces, but cannot eliminate, leakage. 30 separate reserved briefs were prepared; they are not an independent human test result.

| Run | Train/val/test films | Initial val loss | Final restored val loss | Supervised tokens per training epoch |
|---|---:|---:|---:|---:|
| v43_kernel | 157/15/16 | 4.573 | 3.289 | 4,000 |
| v43_premise | 157/15/16 | 3.711 | 3.032 | 10,510 |
| v43_foundation | 157/15/16 | 4.705 | 2.977 | 6,809 |
| v441_abstract | 362/45/53 | 4.041 | 2.543 | 20,948 |

![Adapter learning curves](docs/figures/training_loss.png)

Loss curves use epoch-end evaluations (first value at each epoch; final restored-best evaluation is separately in the table). The fine-tuned models learn the target representation; the human creative quality evidence is inconclusive and sparse. No claim that lower loss proves better stories. 7B generic generation was reported but corresponding training log not supplied; aligned arm not completed in the recorded workflow. Evidence: individual training.json copies, V43_NOTES.md, V44_NOTES.md and V441_NOTES.md. No raw training records or adapter weights bundled here.

## Failure analysis: reasoning budget and convergence
The V4.5–V4.6 matched prompt jobs used 4,096 maximum output tokens. Completion: default 24/24, medium 18/24, high 7/24. Incomplete outputs consumed the output budget largely on reasoning, leaving little or no visible answer. This is observed usage, not evidence of what the model internally thought. Increasing budget in a small follow-up sometimes recovered answers but raised latency. The practical solution is bounded requests, status checks and not automatically equating greater effort with quality.

![Completion](docs/figures/reasoning_completion.png)

V4.8.1 removes thematic restrictions and allows flexible output length. All 36 generations and human ratings complete; 0 rated ≥4. Mean creative potential mini 1.583, full 1.583, full+reasoning 1.792. The models still converge: two independent full-model psychological thrillers share the title The Recall Room and a memory-reconstruction premise; both reasoning-enabled psychological thrillers use audio restoration and future recordings; romantic comedies repeatedly center marriage/wedding services. Long pitch explanations did not establish stronger inventions. This is qualitative coding, not a statistical estimate of the model distribution.

![Open prompt quality](docs/figures/v481_quality.png)
![Open prompt latency](docs/figures/v481_latency.png)

V4.8.1 mean latency: mini 4.449s, full 31.973s, full reasoning 37.714s. Choose mini for the final app because of much lower latency and no consistent demonstrated human preference advantage from the larger model. Restored concise outputs in V4.9. The open-brief experiment also changed genres and length relative to V4.8, so does not isolate prompt specificity. Evidence: `v481_open.json`, aggregate human summary transcribed from the uploaded report (not individual ratings), reasoning logs. No new ratings fabricated.

## V5.1 — integrated live workflow
Student-run index: 17,153 matched, 16,788 indexed, 365 unrated excluded; strict default 137 psychological thrillers and 6 psychological horror films. The exported demo deliberately enabled related genres (628 eligible) and drew six distinct sources, three per candidate. Eight successful calls (seven generation, one embedding), 18,032 tokens and 51.172 cumulative API seconds. Candidate distance .3874; similarity flags 0/2 within six sampled excerpts. Uniform MMR retained both (no pruning test). Eight structural beats and zero structural validation errors; human selected C1, requested clarity, then revised using critique. The revision is verbose and not revalidated; not independently shown superior.

![Live usage](docs/figures/v51_tokens.png)

Evidence: The recorded V5.1 session completed eight API requests, consuming 18,032 tokens and approximately 51.17 seconds of cumulative API latency. Aggregate results are provided in `data/evaluation_summary.json` and `docs/figures/v51_tokens.png`. The original session and detailed measurements are retained locally.

The final repository passes all 209 offline regression tests, including tests for experimental architectures developed after V5.1. These tests use fixtures and mocked API calls where appropriate. A single live session does not establish production reliability or general creative effectiveness.

## Evolution and design decisions
V1–V2 explored baseline, search, causal planning and technique RAG; V3 tested learning preference rather than trusting a critic; V4 trained adapters and compared prompting/reasoning; V4.8 tested mixed pools; V4.8.1 identified convergence under free prompts; V4.9 produced an encouraging recombination signal; V5.1 integrated and scaled the source library with human selection. Historical alternatives are retained for reproducibility and explicitly not all used by the application. No further large rating study required for the course demo, but independent evaluators and a controlled V5.1 comparison would be needed for a generalization claim.
