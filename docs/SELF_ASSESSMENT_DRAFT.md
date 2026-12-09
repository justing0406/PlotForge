# Self-assessment transfer sheet (NOT the official Canvas template)

Student: [confirm name]  ·  Solo: [confirm]  ·  Repository: [actual URL]

Copy the following 15 selections and evidence into the official template from Canvas. Do not submit this substitute unless the course explicitly permits it.

1. **Completed project individually without a partner (10 points)** — Student confirmation of solo project; ATTRIBUTION.md / Individual Contributions. Confirm no human partner. AI assistance is disclosed, not represented as independent coding.

2. **Collected or constructed original dataset through substantial engineering effort (10 points)** — `plotforge/catalog51.py:30–95` (`build`); `experiments/evidence/v51_live_metrics.json`; 17,153 matched, 16,788 indexed. Original join/curation, not an originally authored movie corpus. Data terms apply.

3. **Developed a retrieval-augmented generation system with a custom retrieval pipeline (10 points)** — `plotforge/retrieval.py:18–20` (`chunk`); `plotforge/retrieval.py:22–31` (`bm25`); `plotforge/retrieval.py:36–67` (`TechniqueIndex`); `V23_NOTES.md`, `experiments/evidence/v23_corporate.json`. V2.3 field-based chunking, lexical+dense RRF, redundancy reranking; V5.1 uses different retrieval. Do not claim measured RAG quality improvement for V2.3.

4. **Deployed model as functional web application with user interface (10 points)** — `plotforge/app51.py:90–104` (`handler`); `plotforge/web51/`; `experiments/evidence/v51_live_session.json`. Verified on localhost only; course interpretation of deployed may require hosting. Hosted profile is prepared, not yet hosted.

5. **Modified/Adapted a transformer language model by fine-tuning for your task (7 points)** — `plotforge/generative43.py:82–102` (`train`); `plotforge/generative44.py:42–62` (`train`); `experiments/evidence/*_training.json`. Training completed, not demonstrated creative superiority. Do not claim full-model fine-tuning.

6. **Modified a language model using PEFT such as LoRA (stackable) (3 points)** — `plotforge/generative44.py:35–40` (`load_quantized`); same training functions and logs. Explicit stackable add-on. 4-bit frozen base + low-rank adapters.

7. **Applied instruction tuning or SFT on a custom instruction-formatted dataset (stackable) (3 points)** — `plotforge/generative43.py:71–75` (`encode`); `plotforge/cinematic441.py:234–271` (`prepare`); training dataset metadata. Weak AI-derived film targets; no claim of human approval. Explicit stackable add-on.

8. **Built multi-stage ML pipeline connecting outputs of one model to inputs of another (7 points)** — `plotforge/app51.py:62–88` (`rank`); `plotforge/app5.py:77–91` (`develop`); live session: generator → embedding → user selection → director/plan/writer/critic. Distinct orchestration of generation and embeddings; not another claim for the V2.3 retriever.

9. **Compared multiple model architectures or approaches quantitatively with controlled experimental setup (7 points)** — `plotforge/recombine49.py:76–81` (`jobs`); `plotforge/recombine49.py:190–210` (`report`); V4.9 run/report, figures. Same model, genre, target length; added source context; single rater, 6 pairs; no significance claim.

10. **Conducted ablation study systematically varying at least two independent design choices (7 points)** — `plotforge/structural_study.py:142–175` (`evaluate`); `v34b_unrecognized_results.json`: ratings vs ratings+semantic vs ratings+structural vs combined, same outer folds. Independent feature-block inclusion; not a hyperparameter sweep. With-reference arm separate, not required.

11. **Performed error analysis with visualization and discussion of failure cases (7 points)** — `EXPERIMENTS.md` sections on reasoning truncation and creative convergence; `reasoning_completion.png`; V4.5/V4.6/V4.8.1 logs. Discuss observed modes and budget failures, not hidden model mechanisms.

12. **Applied feature engineering (5 points)** — `plotforge/structural_study.py:98–128` (`prepare`); `plotforge/structural_study.py:130–130` (`vector`); `V34B_NOTES.md`. Derived normalized ratings, length, structural rubric and fixed embedding projection; distinct from comparing feature blocks. If staff treats this as overlap, omit.

13. **Implemented proper train/validation/test split with documented split ratios (3 points)** — `plotforge/cinematic421.py:16–21` (`group`); `plotforge/cinematic421.py:23–65` (`curate`); `plotforge/cinematic_dataset.py:32–34` (`split_for`); V4.3 and V4.4.1 training metadata. Known-family grouping is heuristic, not proof of zero leakage. Test split held out from adapter selection.

14. **Documented a design decision based on technical tradeoffs with evidence (3 points)** — `EXPERIMENTS.md` V4.8.1 latency and creative ratings; `docs/figures/v481_latency.png`; mini chosen for V5.1. Use latency/quality trade-off, not claim a second controlled-comparison item for the same V4.9 experiment.

15. **In ATTRIBUTION.md, substantive account of AI development tools (3 points)** — `ATTRIBUTION.md`, file-level attribution audit and student-confirmed debugging/design record. Conditional on student verification and accurate code comments; not independently authored code.

Uncapped total 95; maximum ML award 73. For Directions and Cohesion, refer to RUBRIC_EVIDENCE.md, check only items actually completed.

## Personal reflection — student to complete

Use the prompts in REFLECTION_GUIDE.md. The official template and actual video URLs were not supplied.
