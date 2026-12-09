# PlotForge final submission materials — read first

This is an overlay for the existing V5.1 project, not a replacement for the project code. It includes updated documentation and requirements, eight figures, draft self-assessment evidence, video scripts, a personal reflection scaffold, and private run/training evidence. Review and back up your current files before extracting. No API keys or raw CMU/MovieLens downloads are included. Some evidence contains derived film material and private ratings; do not put this ZIP or experiments/evidence into a public repo. Use approved private sharing only after checking applicable terms.

```sh
cd ~/Downloads/plotforge_starter
# Back up or commit safe existing changes first; inspect what will be replaced.
unzip -l ~/Downloads/plotforge_final_submission.zip
unzip -o ~/Downloads/plotforge_final_submission.zip
python -m pip install -r requirements.txt
python tools/audit_ai_attribution.py
python tools/audit_ai_attribution.py --apply-known
python -m unittest discover -s tests
```

Inspect `git diff`, confirm your attribution and fill actual video URLs. Verify the official course logistics, durations and deadline in Canvas. Transfer `docs/SELF_ASSESSMENT_DRAFT.md` to the official template and write your own reflection. Follow `docs/SUBMISSION_CHECKLIST.md` before staging or submitting anything. The separate `plotforge_hosted_demo.zip` is a direct-only deployment profile, not the full movie-catalog application. Remote hosting and paid API requests from that profile have not been verified.
