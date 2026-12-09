# V2.1: Diverse concept exploration

AI-generated patch; review and document your own modifications in ATTRIBUTION.md.

Adds `--method diverse`, which predicts default tropes, generates 16 structured concepts, independently scores them in one batch, embeds them, selects three via MMR, develops them and applies existing V1 critics. No revision rounds in this method yet; `--rounds`, `--width` and `--no-branching` affect legacy methods only. `--no-tropes` and `--no-mmr` are independent ablation flags. Embeddings remain enabled in both conditions for measurement. Quality gate retains V1 semantics (no fatal flags), not an absolute quality guarantee.

The first concept is selected by quality; subsequent choices maximize lambda * quality - (1-lambda) * maximum rescaled cosine similarity to selected concepts. Scores are normalized to [0,1], cosine similarity rescaled to [0,1]. Diversity is mean and minimum pairwise cosine distance (1-cosine), not proof of originality. The JSON includes concepts, embeddings, ratings, selection trace, selected IDs, diversity, full plot candidates, critic reviews and API usage.

Default: 15 generation/review calls + one batched embedding call. Live API not tested; 7 offline tests passed. Generation may fail validation if JSON is incomplete or concept count differs; failure logged, no automatic retry. Compare multiple briefs and use identical concept pools for isolated MMR analysis (rerun select_mmr offline with stored ratings and vectors). No model training or external film database yet.
