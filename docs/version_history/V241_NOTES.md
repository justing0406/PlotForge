# V2.4.1 — recovery and soft length targets

The 130-word hard limit rejected valid JSON batches in both V2.4 live runs. Remove that gate; retain exact row count, nonempty string fields and duplicate checks. New prompts target one concise sentence per field. Record word counts for analysis, not rejection.

`--recover-run` accepts a prior trajectory log, checks matching configuration, and reuses the first schema-valid response for each matching premise/trajectory prompt. It records zero-based original call indices in `recovered_call_indices`. This avoids cherry-picking later retries. It is not a general checkpoint/resume mechanism: retrieval, ratings, embeddings, planning, and final evaluation may still execute. Recovery matches the exact brief and premise; unmatched stages generate normally. Keep the original source log, because recovered generation usage is not included in the new call totals. For total historical cost, report original and new usage separately. Recovered batches may be longer than the new prompt targets.

Offline: 36 tests passed; confirmed recovery of 24 corporate trajectories (calls 0, 3, 6) and three motel premises (call 0) from the actual logs. Live API not tested. AI-generated changes; document in ATTRIBUTION.md.
