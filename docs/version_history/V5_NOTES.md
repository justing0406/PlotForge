# PlotForge V5 — application integration

## Start locally
From the existing PlotForge repository (V4.9 installed), activate your virtual environment, run `python -m pip install -r requirements.txt`, set `OPENAI_API_KEY` in your terminal without sharing it, then run:

```sh
python -m plotforge.app5 --max-calls 60
```

Open http://127.0.0.1:8501. The existing repository and its research commands are unchanged. A recorded V4.9 pilot can be loaded without a key or paid generation calls. Live actions require an API key and access to the pinned mini model. Override with `PLOTFORGE_APP_MODEL` only if necessary; record that model change in your demonstration.

## Demonstration
1. Load the recorded pilot or generate four candidates using mixed mode. Compare direct and recombined premises and inspect their source provenance. The optional inspirations selector fixes two chosen films or uses a chosen film with a sampled partner. Genre aliases map horror to psychological horror, mystery to psychological thriller, and rom-com/dramedy to dark comedy for retrieval only; the actual user brief stays unchanged.
2. Click Analyze diversity / MMR. With the critic disabled, quality weights are uniform; MMR is diversity-only. With it enabled, the V4.8 four-dimensional heuristic is used. All candidates remain visible. Nearest-source similarity is a warning against a 16-reference library, not plagiarism detection. The historical learned ranker is intentionally not deployed due to out-of-distribution inputs and incomplete validation.
3. Select a premise and provide direction. The director proposes a story, an optional planner emits a causal graph checked by the existing V2.2 deterministic validator, a writer develops the treatment, and a director critiques it. If the plan is invalid it is retained for inspection but not supplied as a validated plan to the writer. Structural validation does not verify semantic causality. Development retains completed stages after a failure.
4. Give feedback to revise the latest draft for the selected candidate. Export the session JSON and treatment TXT. Export before reloading or leaving the page; session data lives only in the browser tab and is not durable server-side.
5. Open Research to inspect historical measured results and caveats. `data/v5_v49_results.json` is the exact supplied V4.9 report; `data/v5_research.json` is a curated summary of reported historical experiments, not a new evaluation run. Keep raw artifacts in the submission repository separately.

## Budget and security
Generation: 2–8 calls. Ranking: one embedding batch plus optional one critic call. Development: 3 calls or 4 with causal plan. Revision: one call. Default global per-process cap: 60 attempts including failed requests; server restart resets it. This is not a billing limit. API keys stay server-side in environment variables, never in exports. User inputs and AI outputs are rendered as text, not executable HTML. The app does not implement public multi-tenant accounts or permanent storage.

## Deployment preparation (not deployed)
Use a private HTTPS reverse proxy / hosting service, set `OPENAI_API_KEY`, `PLOTFORGE_APP_PASSWORD` (at least 12 characters), and `PORT` if required. Start command:

```sh
python -m plotforge.app5 --host 0.0.0.0 --max-calls 60
```

Remote binding requires a password; HTTP Basic username is `plotforge`. Never expose Basic authentication over plaintext HTTP; terminate TLS at the host. The app uses a custom request header and no CORS permission for state-changing requests. Restrict access to intended evaluators; no public unattended deployment is recommended with a shared API key. For production use, add durable quotas, authentication, persistence and operational monitoring. A Dockerfile is included for a private demo, not verified against a hosting provider. The `PORT` defaults to 8501.

## Evidence and attribution
V5 reuses V4.9 generation and seeded retrieval, V4.8 ranking and embeddings, V2.1 MMR, V2.2 plan validation, and V4.1 director/writer prompts. All new code and dashboard summaries are AI-assisted. Human selection and feedback are explicit. Existing historical training, data and evaluation modules remain separate. Do not describe untested components as live validated. Offline regression tests use mocks; the live API and hosted deployment have not been tested here. The final README/SETUP/ATTRIBUTION and rubric self-assessment still need to reflect the actual project repository, human contributions and recorded video URLs.
