# Final repository layout and submission checklist

The course requires a public GitHub/GitLab repository and 3–5-minute demo plus 5–10-minute technical walkthrough stored in `videos/`. Use the official editable DOCX self-assessment on Gradescope (not PDF). Review the draft identity fields, reflection and checked items. The official template lists reflection as 2 points in the row but 3 in the heading/handout; ask course staff if needed. Both interpretations can reach the 15-point directions cap if other applicable items are completed.

## Apply after backing up your existing work

Extract this update in your repository root. It updates README, recording guide, attribution tool and legacy Dockerfile; creates models/notebooks/videos resources and an aggregate data file. The optional hosted demo archive remains separate. Run:

```
python tools/organize_submission.py
python tools/organize_submission.py --apply
python tools/audit_ai_attribution.py
python -m unittest discover -s tests > docs/local_regression.txt 2>&1
tail -5 docs/local_regression.txt
```

This relocates `plotforge/` to `src/plotforge/` and adds a relative symlink at the root, preserving existing Python commands on macOS/Linux. Only three root path expressions are changed; original code and local data remain intact. The migration passed 193 tests in a reconstructed repository, not on your current machine. The new notebook is a post-experiment aggregate-data review, not a historical training notebook. Use `src/plotforge/` when pointing graders to source. Historical references to `plotforge/` still resolve via the symlink. File-level attribution remains; line numbers may shift with comments, so use stable function names.

## Before making the repository public

Course requires public access, but dataset licenses and private artifacts still matter. Do NOT publish the complete raw movie corpus, MovieLens records, SQLite index, film-derived training data or private user judgments without checking rights. Use authorized download/build instructions in SETUP.md and aggregate results in `data/evaluation_summary.json`. Ask course staff how to provide any restricted evidence privately; make sure every claimed rubric item's evidence can actually be inspected. Public documentation and aggregate figures are not a substitute for unavailable raw evidence when the grader requires it. Review other data files, trained weights, generated outputs, source terms, and existing Git history as well. Do not commit private self-assessment (NetID), API keys, or raw logs with personal data. The instructions do not require remote application hosting; a separate direct-only hosted profile is optional and must not be misrepresented as full catalog deployment.

Merge ignore rules in `docs/SUBMISSION_CHECKLIST.md` into `.gitignore`. Review tracked files AND history before making public; ignore rules do not untrack existing files. Inspect `git status --short`, `git ls-files`, and `git diff --stat`. If secrets were previously committed, rotate them before publishing and clean history appropriately. If restricted data were committed, remove them from public history or create a clean reviewed submission repository. Do not blindly `git add .`.

## Final steps

1. Record the 3–5-minute no-code demo and 5–10-minute technical walkthrough. Save both actual videos in `videos/`, use direct relative README links (e.g. `[Demo](videos/demo.mp4)`), verify duration, audio and public access; use an approved storage strategy if too large.
2. Review README's ordered required sections, remove placeholders, and confirm ATTRIBUTION.md reflects actual student contributions including debugging and design.
3. Complete official DOCX identity, URL, reflection and checkboxes. Keep ML at no more than 15 selections. Update totals only once items are verified. Do not claim remote deployment unless verified; the existing 10-point local web-app claim may depend on staff interpretation.
4. Ensure source and documentation, data-access scripts, approved evidence, videos, model configurations, notebook and dependency file are visible in public repository. Ask instructor how to share restricted artifacts safely. Verify repo and links in a logged-out browser.
5. Submit the public repo link and editable DOCX on Gradescope yourself, then confirm receipt.
