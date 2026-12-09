# Rubric evidence map — draft for official Canvas template

Maximum ML award 73; at most 15 selections. These 15 proposed items total **95 uncapped points**, not an awarded grade. One piece of work per item, except explicit stackable PEFT/SFT. Remove claims if the instructor considers evidence overlapping or insufficient. File/line anchors refer to the reconstructed V5.1 code; check your actual repository before submission.

| # | Exact or shortened rubric item | Points | Code and evidence | Conditions / caveats |
|---|---|---:|---|---|
| 1 | Completed project individually without a partner | 10 | Student confirmation of solo project; ATTRIBUTION.md / Individual Contributions. | Confirm no human partner. AI assistance is disclosed, not represented as independent coding. |
| 2 | Collected or constructed original dataset through substantial engineering effort | 10 | `plotforge/catalog51.py:30–95` (`build`); `experiments/evidence/v51_live_metrics.json`; 17,153 matched, 16,788 indexed. | Original join/curation, not an originally authored movie corpus. Data terms apply. |
| 3 | Developed a retrieval-augmented generation system with a custom retrieval pipeline | 10 | `plotforge/retrieval.py:18–20` (`chunk`); `plotforge/retrieval.py:22–31` (`bm25`); `plotforge/retrieval.py:36–67` (`TechniqueIndex`); `V23_NOTES.md`, `experiments/evidence/v23_corporate.json`. | V2.3 field-based chunking, lexical+dense RRF, redundancy reranking; V5.1 uses different retrieval. Do not claim measured RAG quality improvement for V2.3. |
| 4 | Deployed model as functional web application with user interface | 10 | `plotforge/app51.py:90–104` (`handler`); `plotforge/web51/`; `experiments/evidence/v51_live_session.json`. | Verified on localhost only; course interpretation of deployed may require hosting. Hosted profile is prepared, not yet hosted. |
| 5 | Modified/Adapted a transformer language model by fine-tuning for your task | 7 | `plotforge/generative43.py:82–102` (`train`); `plotforge/generative44.py:42–62` (`train`); `experiments/evidence/*_training.json`. | Training completed, not demonstrated creative superiority. Do not claim full-model fine-tuning. |
| 6 | Modified a language model using PEFT such as LoRA (stackable) | 3 | `plotforge/generative44.py:35–40` (`load_quantized`); same training functions and logs. | Explicit stackable add-on. 4-bit frozen base + low-rank adapters. |
| 7 | Applied instruction tuning or SFT on a custom instruction-formatted dataset (stackable) | 3 | `plotforge/generative43.py:71–75` (`encode`); `plotforge/cinematic441.py:234–271` (`prepare`); training dataset metadata. | Weak AI-derived film targets; no claim of human approval. Explicit stackable add-on. |
| 8 | Built multi-stage ML pipeline connecting outputs of one model to inputs of another | 7 | `plotforge/app51.py:62–88` (`rank`); `plotforge/app5.py:77–91` (`develop`); live session: generator → embedding → user selection → director/plan/writer/critic. | Distinct orchestration of generation and embeddings; not another claim for the V2.3 retriever. |
| 9 | Compared multiple model architectures or approaches quantitatively with controlled experimental setup | 7 | `plotforge/recombine49.py:76–81` (`jobs`); `plotforge/recombine49.py:190–210` (`report`); V4.9 run/report, figures. | Same model, genre, target length; added source context; single rater, 6 pairs; no significance claim. |
| 10 | Conducted ablation study systematically varying at least two independent design choices | 7 | `plotforge/structural_study.py:142–175` (`evaluate`); `v34b_unrecognized_results.json`: ratings vs ratings+semantic vs ratings+structural vs combined, same outer folds. | Independent feature-block inclusion; not a hyperparameter sweep. With-reference arm separate, not required. |
| 11 | Performed error analysis with visualization and discussion of failure cases | 7 | `EXPERIMENTS.md` sections on reasoning truncation and creative convergence; `reasoning_completion.png`; V4.5/V4.6/V4.8.1 logs. | Discuss observed modes and budget failures, not hidden model mechanisms. |
| 12 | Applied feature engineering | 5 | `plotforge/structural_study.py:98–128` (`prepare`); `plotforge/structural_study.py:130–130` (`vector`); `V34B_NOTES.md`. | Derived normalized ratings, length, structural rubric and fixed embedding projection; distinct from comparing feature blocks. If staff treats this as overlap, omit. |
| 13 | Implemented proper train/validation/test split with documented split ratios | 3 | `plotforge/cinematic421.py:16–21` (`group`); `plotforge/cinematic421.py:23–65` (`curate`); `plotforge/cinematic_dataset.py:32–34` (`split_for`); V4.3 and V4.4.1 training metadata. | Known-family grouping is heuristic, not proof of zero leakage. Test split held out from adapter selection. |
| 14 | Documented a design decision based on technical tradeoffs with evidence | 3 | `EXPERIMENTS.md` V4.8.1 latency and creative ratings; `docs/figures/v481_latency.png`; mini chosen for V5.1. | Use latency/quality trade-off, not claim a second controlled-comparison item for the same V4.9 experiment. |
| 15 | In ATTRIBUTION.md, substantive account of AI development tools | 3 | `ATTRIBUTION.md`, file-level attribution audit and student-confirmed debugging/design record. | Conditional on student verification and accurate code comments; not independently authored code. |

**ML cap scenario:** if all accepted, min(95,73)=73. Excluding web deployment (10), feature engineering (5), and AI attribution (3) still leaves 77 nominal points; not a guarantee of full credit. Other overlapping/partial claims could reduce score further. Do not select extra items in the template without replacing a selection.

## Following Directions (cap 15)
| Criterion | Pts | Status |
|---|---:|---|
| Official self-assessment | 3 | Transfer this evidence to course template, submit on Gradescope |
| SETUP.md | 1 | Draft supplied, verify clean machine |
| ATTRIBUTION.md | 1 | Draft supplied, verify student contributions and comments |
| requirements.txt/environment.yml | 1 | Updated dependencies; test on Mac |
| README What it Does | 1 | Supplied |
| README Quick Start | 1 | Supplied |
| README Video Links | 1 | Pending actual links |
| README Evaluation | 1 | Supplied |
| Demo video | 2 | Pending actual recording, duration and audience check |
| Technical walkthrough | 2 | Pending actual recording, duration check |
| Reflection | 3 | Pending student's own verified reflection |

Solo nominal total 17, capped 15. Individual Contributions for teams does not apply to solo work. The handout links separate logistics page; duration and deadline not verified here.

## Cohesion (cap 15)
- Unified goal (3): README research question and architecture.
- Demo motivation (3): record a nontechnical filmmaking scenario.
- Meaningful research question linked to research (3): `docs/TECHNICAL_OVERVIEW.md`, literature on retrieval, MMR, transformer adaptation.
- Synergy explained (2): technical video, show generator-to-embedding-to-development data flow.
- Progression (2): `EXPERIMENTS.md`, negative results drive design.
- Design justification (2): quality/latency and failure analysis.
- Evaluation aligned (2): human preferences, diversity, source resemblance, efficiency; clearly distinguish proxies.
- No unrelated components (2): explain adaptation/preference experiments as evaluated alternatives; not all in live pipeline.
- Clean code (2): `docs/SUBMISSION_CHECKLIST.md`; archive artifacts, keep active code and historical experiment modules clearly mapped.

**Do not claim** successful DPO/RLHF, benchmark superiority, independent human generalization, full-catalog plagiarism detection, production-grade deployment, or >1M supervised training tokens. DPO code exists but no completed alignment experiment. Keep the rubric template's exact wording and actual evidence locations.
