# Final recording guide (confirmed course requirements)

Demo: 3–5 minutes, no code. Target 4:00. Technical walkthrough: 5–10 minutes. Target 8:00. Record your own narration and edit to fit. Save actual videos in `videos/`, link them directly from README, and test access while logged out. Never show API keys, account details, private ratings, raw plot summaries, or restricted source datasets. Use the local V5.1 app; the optional hosted direct-only profile is not equivalent. Label any prerecorded session or screenshot honestly. Rehearse before recording; if a live request takes too long, cut the wait rather than exceeding the time limit.

## Demo — target 4:00

**0:00–0:35 — motivation; show Studio home, no code.**
“A filmmaker might know they want to make a psychological thriller, but not know what the film should actually be about. I started PlotForge because ordinary AI brainstorming kept returning familiar plots, even when I asked it to be original. PlotForge is a creative collaborator that helps a filmmaker explore different directions, pick a premise and develop it without giving up control.”

**0:35–1:25 — creative brief and generation.** Choose genre, same-genre policy, 4 candidates, 3 sources, rating 3.5, 100 votes. If using the existing two-candidate session instead, describe its related-genre policy and actual counts. Show the eligible count and different sampled sources.
“The system combines film summaries and audience metadata into a searchable catalog of 16,788 movies. A broad genre request is enough to get started. Instead of asking the model the same question repeatedly, PlotForge samples different movie inspirations for each candidate and asks it to reinvent their creative elements. Sources are visible, so I can inspect what inspired an idea. Ratings are a filter, not a measure of artistic merit.”

**1:25–2:00 — compare and shortlist.** Show actual premises and Analyze diversity / MMR. Explain that distinctness is approximate. Select any premise, not necessarily the first shortlist item.
“Some ideas will still be weak. I can see all of them, compare them and choose the one that interests me. PlotForge can suggest a diverse shortlist and flag strong resemblance to sampled sources. It is not a plagiarism checker, and its recommendations do not replace my judgment.”

**2:00–3:15 — development and revision.** Show the saved choir example or an actual new session. Show the proposal, draft, critique, your feedback, and revision. Scroll through a few concrete changes, not the entire text. If replaying, say “Here is a previously generated session.”
“Once I select a premise, I can direct the development. In this example, a choir founder disappears and a counselor encounters conflicting accounts. I asked the system to make the situation clearer. It proposes a story, can check the structure of its narrative plan, writes a treatment, then critiques the result. I can ask for specific revisions. Here the revised version gives the witnesses clearer motivations and establishes the disappearance earlier. The original draft remains available.”

**3:15–4:00 — evidence and closing.** Show the research dashboard, V4.9 preference and diversity figure, and export.
“I tested several ways to improve generation. In a small blind pilot I preferred the recombined idea five times out of six, and the generated ideas were more semantically varied. That is promising but not proof that this works for everyone. Other experiments found that larger models, more reasoning and fine-tuning did not reliably produce better ideas. PlotForge brings those lessons together in a tool that keeps the filmmaker in charge. I can export the treatment, source provenance and generation history.”

## Technical walkthrough — target 8:00

**0:00–0:45 — research question and architecture.** Show README and `docs/TECHNICAL_OVERVIEW.md`. Explain baseline vs retrieval-assisted generation; human selects before development. Explain which components are historical experiments and which are live.

**0:45–1:45 — dataset construction.** Open `src/plotforge/catalog51.py` at `build` and sampling methods. Explain the unique normalized title/year join, exact-summary deduplication, aggregation of MovieLens ratings, exact genre labels and tag agreement. 17,153 matched, 16,788 indexed; default strict psychological thriller pool 137, broader pool 628. Explain seeded sampling without replacement, summary truncation, and provenance. Dataset terms: local corpus is regenerated from authorized sources rather than bundled.

**1:45–2:50 — transformer adaptation.** Open `generative43.py` at `encode`/`train` and `generative44.py` at `load_quantized`/`train`. Explain next-token prediction, Q/K/V attention and causal mask. Point to answer-only labels (-100 masks prompt tokens), grouped train/validation/test splits, LoRA W'=W+(alpha/r)BA, rank 16, alpha 32, and QLoRA's frozen NF4 base. Show `docs/figures/training_loss.png`: 1.5B kernel 4.573→3.289; 7B abstract 4.041→2.543. State lower validation loss does not establish creative improvement.

**2:50–4:00 — retrieval and selection.** Open `retrieval.py` `TechniqueIndex`, show historical lexical BM25 + dense reciprocal-rank fusion and redundancy reranking. Distinguish that from final catalog sampling. Open `app51.py` `rank` and `ensemble48.py` selection helpers. Explain cosine similarity, distance 1−cosine, MMR greedy relevance-minus-redundancy objective. Uniform scores mean diversity only; two candidates retained out of two does not demonstrate pruning. Source similarity screen covers sampled excerpts only.

**4:00–5:10 — preference model and ablation.** Open `structural_study.py` `prepare` and `evaluate`; explain 1,536→16 seeded projection, structural scores, class-balanced logistic regression and training-fold scaling. Show ratings, semantic and structural feature-block ablation in EXPERIMENTS.md. Only 6 positive original examples among 93 binary-labeled originals, so generalization is limited. Show AUC/AP distinctions and explain why ranker is not live.

**5:10–6:15 — controlled evaluation and failure analysis.** Show V4.9 preference/diversity figures (same model and length target, 6 pairs; 5 wins, distance .279→.435, not significant). Show reasoning completion and V4.8.1 latency/quality figures. Explain budget truncation and conceptual convergence, not hypothetical hidden mechanisms. Mini and full scored 1.58/5, reasoning 1.79/5; no accepted ideas in 36 ratings. Mini was much faster. Explain why the larger catalog is a functional scale-up, not a new validated improvement claim.

**6:15–7:25 — integrated workflow.** Open `app51.py`, `app5.py` `develop`/`revise`, and `planning.py` validator. Walk through actual generation→embedding→human selection→director→plan→writer→critic→revision. Show `v51_live_metrics.json`: eight successful calls, 18,032 tokens, 51.172 cumulative API seconds, no structural-plan errors. Explain that graph validation checks dependencies, not story merit; revision not revalidated. Show export and test log.

**7:25–8:00 — personal contribution, limitations and next steps.** Explain what you actually proposed, ran, rated and verified; disclose that ChatGPT generated substantial code, tests and docs. Name a real debugging episode and how you worked through it. State next steps: independent held-out human evaluation, calibrated similarity, subgenre coverage. Do not claim hosted deployment until verified or state that all code was personally authored.

Rehearse the mathematical mechanisms in `TECHNICAL_OVERVIEW.md` rather than reading a script mechanically. Actual video lengths and timestamps must be checked after recording. Use the recorded timestamps in the self-assessment if helpful.
