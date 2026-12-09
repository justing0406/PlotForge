# PlotForge | Cinematic invention and development studio

Applied machine learning final project · V5.1. PlotForge helps filmmakers brainstorm diverse cinematic premises and develop selected ideas through a human-directed workflow.

## What it Does
PlotForge is a human-directed film brainstorming and development system. A filmmaker enters a genre or custom creative brief, generates candidate premises directly or with randomly sampled cinematic inspirations from a genre-filtered catalog, explores semantic diversity, selects a premise, and develops it through a director proposal, optional structural causal plan, writer draft, critique and human feedback. It exports the treatment, sources and request history. The research question is whether retrieval, model adaptation and creative search can reduce repetitive LLM ideas and better align generation with human creative preferences. It does not guarantee original or commercially successful films.

## Quick Start
From the repository root, use Python 3.11 (or a verified compatible version):
```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests
python -m plotforge.app51 --port 8502 --max-calls 60
```
Open http://127.0.0.1:8502/. The recorded V4.9 pilot can be loaded without an API key; live generation requires `OPENAI_API_KEY` set locally. For the full catalog, follow [SETUP.md](SETUP.md) to download authorized sources, build the index and review source/API terms before enabling `--ack-source-terms`. Do not commit keys or raw datasets. Save JSON before refreshing.

## Video Links
- Nontechnical demo: [ADD ACTUAL VIDEO LINK BEFORE SUBMISSION]
- Technical walkthrough: [ADD ACTUAL VIDEO LINK BEFORE SUBMISSION]
- Hosted demonstration: **[ADD ONLY AFTER HOSTING AND VERIFYING]** (optional restricted-data-free profile; full catalog remains local).

## Evaluation
| Experiment | Measured result | Interpretation |
|---|---|---|
| V4.9 direct vs recombination | 5/6 paired preferences; cosine distance .279 → .435 | Promising small pilot, not significant proof of superiority |
| V3.4A preference classifier | ratings ROC AUC .875; semantic .582; combined .835 | One-rater, genre-held-out development evaluation, 6 positives / 93 original concepts |
| V4.3 Qwen 1.5B LoRA kernel | validation loss 4.573 → 3.289 (best) | Learns supervision; creativity not established |
| V4.4.1 Qwen 7B QLoRA abstract | validation loss 4.041 → 2.543 | Weak film-derived targets; no creativity guarantee |
| V4.8.1 open prompts | 36/36 rated; 0 rated ≥4 | Broad prompts did not eliminate recurring templates |
| V5.1 catalog | 16,788 indexed; 137 eligible psychological thrillers under strict defaults | Larger source pool, not proof of better quality |
| V5.1 live workflow | 8/8 API calls; 18,032 tokens; 51.172 cumulative API seconds; 0 structural-plan errors | Functional integration verified; no independent quality score |

![V4.9 comparison](docs/figures/v49_diversity.png)

Public-safe aggregate evaluation data are in `data/evaluation_summary.json`; additional evidence is retained locally pending permitted course-staff access. See [EXPERIMENTS.md](EXPERIMENTS.md) for controls, charts, failures and reproducibility; [TECHNICAL_OVERVIEW.md](docs/TECHNICAL_OVERVIEW.md) for architecture and references; [RUBRIC_EVIDENCE.md](docs/RUBRIC_EVIDENCE.md) for grading evidence.

## Architecture
Source code is located in `src/plotforge/`; the root `plotforge` symlink preserves existing commands on macOS/Linux. See `docs/FINAL_LAYOUT.md`.
`catalog51` builds and filters a SQLite index; `app51` samples source sets and orchestrates generation; `recombine49` contains the earlier controlled pilot; `ensemble48` supplies diversity-aware selection; `app5` and `planning` supply the director, writer and structural validation workflow. Historical modules implement alternative retrieval, preference models and adapter training. They are research artifacts, not prerequisites for using the final generator beyond its imported dependencies.

## Individual Contributions
Solo project (student to confirm). The student designed the filmmaking use case, proposed and challenged creative strategies, ran local/API/GPU experiments, supplied human judgments, and tested the integrated application. ChatGPT generated substantial implementation, test, analysis and documentation code. See [ATTRIBUTION.md](ATTRIBUTION.md) and verify the account before submitting. No claim that the student manually authored all code.

## Data and limitations
The catalog combines the CMU Movie Summary Corpus and MovieLens 32M under their respective terms. Keep source data, derived datasets, model artifacts and private experiment exports out of public repositories until permissions and privacy are reviewed. The hosted profile does not include the full catalog. See [ATTRIBUTION.md](ATTRIBUTION.md), [SETUP.md](SETUP.md) and [LIMITATIONS.md](docs/LIMITATIONS.md).
