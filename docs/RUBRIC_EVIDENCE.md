# Rubric evidence map

Final application: V5.1. V5.2 and V5.2.1 are retained as exploratory alternatives, not the final generator. The following 14 ML claims total 85 uncapped points (category maximum 73). These are proposed claims, not awarded points. The official self-assessment is submitted separately.

| Rubric item | Points | Public evidence |
|---|---:|---|
| Solo project | 10 | [Attribution](../ATTRIBUTION.md); README Individual Contributions |
| Original dataset construction through substantial engineering | 10 | [catalog51.py](../src/plotforge/catalog51.py); EXPERIMENTS.md V5.1: 17,153 matched, 16,788 indexed |
| Custom RAG pipeline | 10 | [retrieval.py](../src/plotforge/retrieval.py), TechniqueIndex; [V2.3 notes](version_history/V23_NOTES.md): BM25, dense retrieval, reciprocal rank fusion and redundancy reranking |
| Transformer fine-tuning | 7 | [generative43.py](../src/plotforge/generative43.py), [generative44.py](../src/plotforge/generative44.py); EXPERIMENTS.md V4.3/V4.4.1; [loss curves](figures/training_loss.png) |
| PEFT (stackable) | 3 | generative44.py; [training configurations](../models/training_configurations.json): LoRA/QLoRA |
| Supervised instruction fine-tuning (stackable) | 3 | generative43.py; [cinematic441.py](../src/plotforge/cinematic441.py); training configurations |
| Multistage ML pipeline | 7 | [app51.py](../src/plotforge/app51.py), [app5.py](../src/plotforge/app5.py); technical walkthrough; EXPERIMENTS.md V5.1 |
| Controlled quantitative comparison | 7 | [recombine49.py](../src/plotforge/recombine49.py); [V4.9 report](../data/v5_v49_results.json); EXPERIMENTS.md V4.9 |
| Ablation of two independent design choices | 7 | [structural_study.py](../src/plotforge/structural_study.py); EXPERIMENTS.md V3.4A/B feature table (semantic and structural feature inclusion) |
| Error analysis with visualization | 7 | EXPERIMENTS.md Failure analysis; [reasoning completion](figures/reasoning_completion.png) |
| Feature engineering | 5 | structural_study.py; [V3.4B notes](version_history/V34B_NOTES.md) |
| Train/validation/test split | 3 | [cinematic421.py](../src/plotforge/cinematic421.py), [cinematic_dataset.py](../src/plotforge/cinematic_dataset.py); EXPERIMENTS.md V4.3/V4.4.1 |
| Technical tradeoffs | 3 | EXPERIMENTS.md V4.8.1; [latency comparison](figures/v481_latency.png) |
| Substantive AI attribution | 3 | [ATTRIBUTION.md](../ATTRIBUTION.md); [source audit](SOURCE_AUDIT.md); source comments |

Additional distinct evidence of computational efficiency: EXPERIMENTS.md V5.1 and [live workflow tokens](figures/v51_tokens.png), reporting eight requests, 18,032 tokens and 51.172 seconds of cumulative API latency. If claimed separately in the official self-assessment, this adds three nominal ML points (15 claims, 88 uncapped); it is distinct from the V4.8.1 model latency/quality comparison.

## Deliverables and cohesion

- [README](../README.md), [setup](../SETUP.md), [attribution](../ATTRIBUTION.md), dependency files and [evaluation report](../EXPERIMENTS.md).
- [Product demo](../videos/demo.mp4) (5:00) and [technical walkthrough](../videos/technical_walkthrough.mp4) (9:51).
- [Technical overview](TECHNICAL_OVERVIEW.md), [limitations](LIMITATIONS.md), [version history](version_history/) and [local regression report](local_regression.txt) (209 passing offline tests).
- The research objective is cinematic creative quality and diversity. Negative results informed the selection of the final architecture.

## Evidence boundaries

The public repository contains aggregate results, configurations, figures, source code and selected project-created artifacts. Raw film datasets, private evaluation records and training artifacts are retained locally, not publicly bundled; see [experiment access notes](../experiments/README.md). The V4.9 six-pair pilot is exploratory, with one human evaluator. Fine-tuning improved validation loss, not established creative quality. The historical hybrid RAG implementation differs from the final catalog-based retriever. The application was run locally; public web deployment, completed DPO/RLHF and comprehensive originality detection are not claimed. AI assistance is disclosed in ATTRIBUTION.md. Course staff determine credit and whether claims overlap.
