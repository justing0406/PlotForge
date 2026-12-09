# Limitations and honest claims
- Human creative preference is subjective, primarily one evaluator; small development samples and repeated genres, no independent test of creative quality. V4.9 5/6 is not statistical significance or an absolute acceptance rate.
- Fine-tuning weak film-derived supervision can encourage imitation or format conformity. No verified superior Qwen creative results, no completed DPO. Known family grouping and lexical screens miss some leakage.
- AI critics are unvalidated creative proxies. The optional historical learned ranker has few positive examples, representation mismatch and invalid extraction batches; not deployed for final live selection.
- Cosine similarity detects a kind of semantic resemblance, not originality or plagiarism. The .85 threshold is heuristic, and the final app compares against sampled excerpts only. Source excerpts may be incomplete, biased, or contain endings.
- Catalog contains older films and broad/noisy genre tags, audience rating bias, title/year mismatch risk. Psychological horror sparse. The catalog fingerprint reproduces source selection only, not stochastic generations.
- Structural graph checks are syntactic/relational, not semantic proof. Revision not automatically revalidated. No independent quality test of the live session.
- Local app has bounded request attempts and basic error handling, not full multi-tenant production hardening. Browser state lost on refresh unless exported. Paid calls can fail; request count is not a monetary cap.
- Raw sources and derived artifacts require terms/privacy review; the separate hosted profile intentionally excludes corpus retrieval. Neither Docker config nor local testing establishes public deployment.
- All claims must be reviewed by the student. AI-generated source and documents must be attributed; no implied manual authorship or fabricated results.
