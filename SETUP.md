# Setup and reproducibility

## Local application
1. Install Python 3.11 or verify your existing Python environment. On macOS, `cd` to the project root.
2. `python3 -m venv .venv` and `source .venv/bin/activate` (reuse your existing venv if already configured).
3. `python -m pip install -r requirements.txt`.
4. `python -m unittest discover -s tests` (193 tests in the reconstructed V5.1 repository, before any additional local changes).
5. Set `OPENAI_API_KEY` in your shell or environment secret manager for live calls; never paste the key into the README, Git, a browser prompt, or a recording. `PLOTFORGE_APP_MODEL` optionally sets a compatible model; historical snapshot availability can change.
6. `python -m plotforge.app51 --port 8502 --max-calls 60` and open http://127.0.0.1:8502/. Stop other servers using the port. The recorded demo is free; live generation, embedding and revision spend credits.

## Large catalog (local academic research only)
Read the source terms and API provider terms before downloading/transmitting any excerpts. The acknowledgement flag does not confer permission. If the files from V4.2 exist, skip downloads.
```sh
mkdir -p data/v42_sources
curl -fL https://www.cs.cmu.edu/~ark/personas/data/MovieSummaries.tar.gz -o data/v42_sources/MovieSummaries.tar.gz
curl -fL https://files.grouplens.org/datasets/movielens/ml-32m.zip -o data/v42_sources/ml-32m.zip
tar -xzf data/v42_sources/MovieSummaries.tar.gz -C data/v42_sources
unzip -o data/v42_sources/ml-32m.zip -d data/v42_sources
python -m plotforge.catalog51 build --ack-source-terms
python -m plotforge.catalog51 stats
python -m plotforge.catalog51 sample --genre 'psychological thriller' --count 4 --sources 3 --seed 51
python -m plotforge.app51 --port 8502 --max-calls 60 --ack-source-terms
```
Build once; do not use `--replace` unless intentionally rebuilding. The SQLite index is `datasets/v51/movie_index.sqlite3`. Default thresholds: rating ≥3.5, votes ≥100. Use strict matching unless intentionally broadening; psychological horror has only 6 eligible strict matches in the reported build. The full catalog is local only. Export the session JSON and text before refreshing. If no catalog, use direct mode or recorded historical pilot, not live catalog recombination.

## Research reproduction
`EXPERIMENTS.md` and the historical Vxx_NOTES files contain commands. Offline reproducible reports are in `experiments/evidence` (private course evidence). Some local training datasets, adapters, and review keys must be retained on the student's machine; they are not reconstructed from metadata. For V3.4A use `python -m plotforge.quality_study --input experiments/evidence/v33_quality.json --output experiments/v34a/reproduction.json` with the private export. For V3.4B use `python -m plotforge.structural_study train --input experiments/evidence/v33_quality.json --cache experiments/evidence/v34b_features.json --exclude-recognized --output experiments/v34b/reproduction.json`. Both are offline. For V4.4.1 use the original manifest/extraction/cache, then `python -m plotforge.cinematic441 prepare --manifest datasets/v44/manifest.json --legacy-cache datasets/v44/extraction.json --cache datasets/v441/cache.json --output datasets/v441/sft --ack-source-terms`.

GPU runs: use a CUDA PyTorch runtime and the corresponding pinned requirements-v43.txt or requirements-v44.txt. Do not install GPU packages into the basic app environment unnecessarily. Exact model revisions, dependency versions, dataset hashes and training settings are in the uploaded training logs. V4.3 example: `python -m plotforge.generative43 train --data datasets/v43 --arm kernel --revision 989aa7980e4cf806f80c7fef2b1adb7bc71aa306 --output experiments/v43/kernel_reproduction`. V4.4.1 example: `python -m plotforge.generative44 train --data datasets/v441/sft --arm abstract --revision a09a35458c702b33eeacc393d103063234e8bc28 --output experiments/v441/abstract_reproduction`. Use fresh output directories. Training logs are evidence of historical runs, not included adapter weights. No new training required for grading demo.

## Deployment
The full source catalog is not bundled or publicly hosted. The separate `plotforge_hosted_demo.zip` is a direct-only, password-protected demonstration profile, no corpus, no film-derived source cards, and no user ratings. It uses the same live generation/development code with a synthetic free illustration and aggregate research metrics. See its DEPLOYMENT.md. It must be deployed and tested with your hosting account before claiming hosted deployment. A Dockerfile is configuration, not evidence of a live deployment. Do not expose the unrestricted local app via a public tunnel.
