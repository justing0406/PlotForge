# PlotForge V4.1.1 — length handling and recovery hotfix

AI-assisted code change. Requires the installed V4.1 project and its existing dependencies. No new dependencies or trained model changes.

## Behavior
- Final evaluation length is unchanged: 250–400 whitespace-separated words, inclusive.
- New drafts target 320–340 words to allow for LLM counting errors.
- When a draft misses the range, the engine edits the closest usable existing draft, with its actual measured word count and target reduction/expansion. It allows at most two edit calls. It does not blindly regenerate from the original proposal.
- If both edits fail, a 150–1200-word intermediate may continue through the director–writer loop. Short fragments and unreasonably long responses still fail explicitly when no usable draft exists. The existing pairwise parent-preserving comparison remains unchanged.
- A final over/underlength plot can receive at most two additional editing requests. For the director arm, if final edits fail, the latest previously accepted, length-valid ancestor is used when available. Otherwise the invalid arm stays in the run's full results, but is excluded from the annotation archive and `arm_plot_ids`; the run is `partial`. B keeps the last length-valid self-revision whenever possible. All edits and their outputs remain in the request journal.
- New run metadata: `engine_version`, `length_events`, `invalid_length_arms`, `pre_length_edit_director_plot`, `final_length_fallback_id`, `request_matched`. The control counts only successful logical LLM requests, not embeddings. If the baseline alone costs more requests than the director, exact matching is impossible; this is flagged, not hidden. Request matching is not token or cost matching.
- The length editor is instructed to preserve the story; semantic preservation is not mechanically verified. The final length normalization is not a new judged creative revision. No new model training or creative policy changes.

## Resume the reported V4.1 failure
Back up the old JSON outside the annotation run glob. Unzip this patch at the project root. Repeat the same V4.1 command, with identical brief, genre, inspirations, model, count, rounds, minimum rounds, patience, retrieval and ranker options, and the same output path. `--max-calls` is per invocation and can be changed.

V4.1.1 supports the pre-revision legacy length failure (baseline or FILL GAPS, three completed over/underlength responses, no revision drafts yet). The original configuration and legacy policy hash remain unchanged. The patch records the legacy request count in `v411_recovery` and replays that exact prefix. It never deletes or reorders paid-for responses. New requests use the new prompts after that boundary. The original output file is updated in place; other legacy checkpoints are not automatically migrated. Keep those files and use original V4.1 or a fresh output path if migration is unsupported. Subsequent V4.1.1 interruptions replay normally.

## Validation
88 offline unit tests pass (81 original + 7 new regression tests). Some pre-existing SQLite ResourceWarnings persist. The uploaded failed horror run was copied into a temporary directory and replayed using the actual nine saved responses. The existing CLI configuration hash and retrieved card corpus matched. With a zero-call budget, all nine records were replayed and no API call was made. The next length-edit request was verified to use the 456-word response (rather than regenerate from the proposal). Two simulated edits and subsequent mocked conversation/control responses completed a full run; a separate interrupted invocation successfully resumed, and a completed replay used zero calls. All nine original records were identical after the test. Mock responses are tests, not new movies or research results. No live API calls were made, so compliance and creative quality still need local verification.

## Evaluation
Use only runs with valid final arms in the annotation archive. Report omitted arms and partial runs, and do not treat this recovery run as a fresh V4.1.1 generation: it includes nine original V4.1 responses. Do not pool it into an independent frozen-system evaluation. No user logs, labels, API credentials, or model weights are distributed with this patch.
