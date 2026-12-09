# V4.3 — generative supervised fine-tuning pilot

The default is Qwen/Qwen2.5-1.5B-Instruct (1.54B parameters, Apache 2.0 model license), deliberately smaller than the planned 7B experiment. Use the same pinned Hugging Face commit, model, hardware and settings across arms. This is ordinary LoRA, not QLoRA, DPO or full-parameter fine-tuning. CUDA PyTorch is required; use a GPU runtime with Python 3.11 and preferably >=16 GB VRAM. Memory fit is not verified. No OpenAI API calls are made. GPU compute may cost money. Review CMU/MovieLens and API terms, attribution and data handling obligations before transferring or training on the data; do not publish source-derived data or adapters without addressing those obligations.

## Local preparation (from project root)

```bash
python -m plotforge.generative43 prepare --review datasets/v421/review_full.csv --manifest datasets/v421/manifest.json --cache datasets/v421/extraction.json --output datasets/v43 --ack-source-terms
```

Both manifest/cache are optional together. CSV-only mode checks the extraction hashes against the supplied fields but cannot authenticate provenance, source fidelity or manual family overrides. It is explicitly provisional and uses no genre conditioning because the CSV lacks genre. Prefer manifest/cache mode (same source metadata and hashes checked, genre conditioned). Blank review decisions are weak supervision, never human approval; rejected/inaccurate/low-potential/ungrounded records excluded. Approved edits require manifest/cache. Shared prompt across arms; targets differ only in representation. Known family split checks and aligned exact/trigram duplicate exclusion. No semantic deduplication or guarantee against pretrained memorization. The uploaded CSV yielded 188 weakly supervised records (157 train, 15 validation, 16 test), no lexical exclusions. Full current manifest/cache not uploaded here; prior V4.2 files cannot verify V4.2.1. Export files hashed. Keep test files untouched during tuning.

Create a minimal cloud bundle (no API key, raw film summaries, SQLite labels or unrelated experiments):

```bash
zip -r v43_gpu_bundle.zip plotforge/__init__.py plotforge/generative43.py plotforge/cinematic421.py plotforge/cinematic_dataset.py requirements-v43.txt data/v421_eval_briefs.json datasets/v43
```

## Cloud GPU shell

Upload and unzip bundle privately on the GPU environment. In Colab use a GPU runtime and run shell blocks with `%%bash`; install dependencies in a separate cell. Keep outputs on persistent storage or download them before disconnecting. No guarantee of free GPU availability. Confirm CUDA before training.

```bash
python -m pip install -r requirements-v43.txt
python -c 'import torch; print(torch.__version__,torch.cuda.is_available()); assert torch.cuda.is_available(); print(torch.cuda.get_device_name())'
```

Resolve a commit once and retain it for all training/generation commands. Save it to a file so different notebook shells use the same value.

```bash
python -c 'from huggingface_hub import HfApi; print(HfApi().model_info("Qwen/Qwen2.5-1.5B-Instruct").sha)' > model_revision.txt
python -m plotforge.generative43 train --data datasets/v43 --arm kernel --revision "$(cat model_revision.txt)" --output experiments/v43/kernel
```

Trainer uses assistant-only token labels (prompt and padding masked), LoRA r16 alpha32 dropout .05 on attention and MLP projections, 3 epochs, 1e-4 learning rate, microbatch 1, accumulation 8, gradient checkpointing; BF16 where supported, FP32 otherwise. Select best epoch by validation loss, save adapters/tokenizer, trainable parameters, package versions, token counts, loss history and cumulative time. Each arm starts from the same unchanged base weights. No silent truncation. Equal examples/epochs/optimizer settings, NOT equal target-token compute; token counts reported. Losses across different target distributions are not directly comparable. Training outputs refuse overwrite; interrupted training leaves checkpoints but this CLI does not implement resume. Use a new output directory for another attempt. The full GPU integration is not tested in this environment (no CUDA or transformers/PEFT installed); inspect first run before training more.

Pilot: generate 3 ideas per brief on 6 genre-balanced briefs (18 per arm) with frozen decoding settings. No reranking or director. Generation checkpoints after each sample, can resume same config. Seeds derived per brief/sample across arms. Exact bitwise determinism across hardware is not promised.

```bash
REV=$(cat model_revision.txt)
python -m plotforge.generative43 generate --arm base --revision "$REV" --brief-count 6 --count 3 --output experiments/v43/base_pilot.json
python -m plotforge.generative43 generate --arm kernel --adapter experiments/v43/kernel --revision "$REV" --brief-count 6 --count 3 --output experiments/v43/kernel_pilot.json
python -m plotforge.generative43 blind --data datasets/v43 --runs experiments/v43/base_pilot.json experiments/v43/kernel_pilot.json --output experiments/v43/blind_pilot
```

Keep `private_key.json` private from raters; review.csv contains blind randomized ideas, brief, rating (1–5; 4/5 accepted), originality and genre_fit (optional 1–5), notes. Save completed review under a new name. Report:

```bash
python -m plotforge.generative43 report --review experiments/v43/blind_pilot/review.csv --key experiments/v43/blind_pilot/private_key.json --output experiments/v43/pilot_metrics.json
```

After infrastructure works, train premise/foundation with same command replacing arm/output. Generate all four on same briefs/count (omit --brief-count for all 30, default count5). Distinct output names. Do not treat the six pilot briefs as independent final evaluation if used to tune: reserve the remaining briefs or author a fresh held-out set. GPT comparison is future work, not implemented in this module. Foundation task may output abstract advice rather than original ideas; count that as failure in human evaluation. Report acceptance, optional originality/genre fit, best-of-N on fully rated groups, lexical diversity, exact duplicate counts, empty/truncated outputs and nearest source trigram overlap (all supplied film representations, not full corpus). Lexical overlap cannot detect paraphrased copying; audit nearest sources and use human review. Single-reviewer descriptive statistics only; no confidence intervals or semantic template metrics yet. Do not select adapters by test set performance. DPO is subsequent work, requires matched original preference pairs.

## Verification

119 offline tests passed (7 new), including CSV export, leakage detection, hash checks, completion masking with fake tokenizer, blind annotation/report. Existing SQLite warnings remain. GPU training, actual tokenizer compatibility, generation and memory requirements not exercised. No model weights trained or downloaded here. References: https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct ; https://huggingface.co/docs/transformers/v4.52.3/main_classes/trainer ; https://huggingface.co/docs/peft/ .
