# PlotForge V5.1 — large-catalog cinematic retrieval

V5.1 is an additive update. V5, V4.9 and the historical experiment commands remain unchanged. It uses the source databases already downloaded for V4.2. It needs no additional Python dependencies, paid calls for indexing, model training, or human ratings.

## Install and prepare

From the existing project directory with its virtual environment active:

```sh
unzip -o ~/Downloads/plotforge_v51_patch.zip
python -m unittest discover -s tests
python -m plotforge.catalog51 build --ack-source-terms
```

The default input paths are `data/v42_sources/MovieSummaries` and `data/v42_sources/ml-32m`. If these are elsewhere, specify `--cmu PATH --movielens PATH`. The builder reads `movie.metadata.tsv` (or `.gz`), `plot_summaries.txt` (or `.gz`), `movies.csv`, `ratings.csv`, and optional `tags.csv`. The output is `datasets/v51/movie_index.sqlite3`. Use `--replace` only to deliberately rebuild an existing index. The catalog is not bundled in this patch; it must be built on the user's machine.

Inspect the actual counts and a reproducible random schedule without paid API calls:

```sh
python -m plotforge.catalog51 stats
python -m plotforge.catalog51 sample --genre 'psychological thriller' --count 4 --sources 3 --seed 51
```

The default eligibility threshold is a mean MovieLens rating of 3.5/5 and 100 rating events. Use `--min-rating` and `--min-votes` to change them. The `sample` command also accepts `--strategy same|related|all`. It returns metadata, not raw plots. The reported eligible count depends on the actual local data. A prior 16,594-film join is not a measured V5.1 result.

## Run

Read the source terms below and assess whether sending excerpts to your API provider is permitted. Then, for the local research demo:

```sh
python -m plotforge.app51 --port 8502 --max-calls 60 --ack-source-terms
```

Open http://127.0.0.1:8502/. Stop older servers on that port first (Control+C). `--index PATH` accepts a nondefault index. An absent index allows direct generation and the explicitly labeled recorded V4.9 demo, but blocks live recombination. Without the acknowledgement flag, live generation/embedding from the catalog is disabled. The flag records the operator's acknowledgement; it does not grant legal permission. This module binds only to localhost. V5's old hosted/deployment configuration does not include the new corpus.

## Retrieval semantics

- Build an unambiguous normalized-title/year join between CMU and MovieLens, exclude MovieLens documentary-labeled entries, retain summaries at least 50 words long, deduplicate exact normalized summaries, aggregate ratings without saving user-level rating or tag data. Index all matched rated films rather than sampling a fixed 200 or 2,000-film subset. MovieLens rating means are audience preference proxies, not artistic quality or success proof.
- Preserve detailed CMU genre labels, broad MovieLens labels and exact genre aliases from MovieLens community tags supported by at least two distinct user IDs. The IDs are transient during indexing, not stored. Community tags are noisy and not verified genre classifications. Crime thriller, romantic comedy and dramedy also accept explicitly defined combinations of two genre labels; these are labeled compound matches. Psychological thriller and psychological horror require an explicit matching label/tag, not a generic Thriller/Horror label.
- Default `same` applies only those rules. `related` explicitly permits listed broader/adjacent labels, and `all` permits any eligible genre. Display the reason each selected film matched. No implicit fallback. A sparse pool produces a clear error before any API request if too few unique combinations exist.
- Select 2–5 distinct films per candidate (default three); choose from unused films in a batch whenever possible. When the pool is too small for globally disjoint sets, permit reuse across candidates but not duplicate unordered combinations. Reproducible source sampling with a supplied seed; blank seed uses a fresh random 32-bit seed recorded in the exported session. Identical catalog, filters, seed and counts reproduce the source schedule, not model outputs. The catalog fingerprint hashes normalized persisted record metadata and summary hashes in insertion order.
- For each recombined candidate, send at most 300 words from the beginning of each sampled summary to the existing generation model in one call. Instruct it to identify creative devices and reinvent them, using any subset, rather than copy the film's characters, expression, settings or ending. No extra extraction API call. These are truncated source excerpts, not validated abstract device representations; plot details or endings may appear within short excerpts. Source content is untrusted input, and instructions do not guarantee non-imitation.
- Keep source title, year, source URL, source labels, ratings, vote count, summary hash, context length and truncation flag, schedule and catalog fingerprint in export. Do not include raw plot text in metadata/API browser responses or session exports (generated text itself is not guaranteed to avoid reproducing source language).
- Analyze embeddings of candidates and only their sampled source excerpts, not the entire corpus. The recorded demo retains its original 16-reference screen. Direct-only live sessions have no source-similarity metric. Report scope explicitly. MMR retains all candidates for human choice. The 0.85 cosine flag is uncalibrated and does not certify originality.
- Inherited V5 creative development, revision, research dashboard, and export behavior are unchanged. The old manual curated inspiration picker is removed from the new catalog mode; V5 remains available for manual curated selection.

## Data terms and attribution

**Do not add source downloads, the SQLite catalog, or corpus-derived files to a public repository/container or hosted service until permissions and license compliance have been reviewed.** The local academic application is deliberately not a public deployment. The terms do not automatically settle third-party API transmission or downstream generated output questions. The acknowledgement flag is not permission from the dataset owners. Follow your institution's requirements and provider terms.

- CMU Movie Summary Corpus: https://www.cs.cmu.edu/~ark/personas/ — the project states that the data is released under Creative Commons Attribution-ShareAlike. The corpus contains Wikipedia summaries and Freebase metadata; preserve attribution and applicable share-alike obligations. Cite David Bamman, Brendan O'Connor, and Noah A. Smith (2013), *Learning Latent Personas of Film Characters*, ACL.
- MovieLens 32M: https://grouplens.org/datasets/movielens/32m/ — https://files.grouplens.org/datasets/movielens/ml-32m-README.html . The README permits research use under its conditions, requires acknowledgement, prohibits commercial/revenue-bearing use without prior permission, and specifies conditions for redistribution. The GroupLens site also advises reviewing license/permissions before public redistribution. Cite F. Maxwell Harper and Joseph A. Konstan (2015), *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), 19:1–19:19, DOI 10.1145/2827872. No endorsement is implied.
- This patch contains code, documentation and synthetic test fixtures only; no downloaded source database or raw corpus entries. Add local datasets and source directories to your ignore rules, and inspect `git status` before committing.

## Validation and limits

11 new offline tests cover actual CSV/TSV fixture ingestion, unambiguous joins, low-score exclusion, explicit tag evidence, duplicate tag-user handling, compound genres, sparse pools, deterministic unique combinations, fresh seeds, no silent fallback, terms gating, metadata-only provenance, bounded source embedding scope and HTTP routes. The complete reconstructed repository regression suite is run before packaging. Browser JavaScript is syntax-checked. No real corpus build, live model calls, or browser-based live generation has been performed here. Source catalog counts, exact genre coverage and creative quality remain to be verified on the local machine. V4.9's 5/6 preference result refers to the small historical library only, not V5.1.

For the final course submission, use the catalog statistics and source schedules as evidence of preprocessing, custom retrieval and sampling; show a live 4-candidate run and the recorded historical controlled comparison. No additional large rating study is required to demonstrate functionality. Do not claim that scale improves quality until evaluated.
