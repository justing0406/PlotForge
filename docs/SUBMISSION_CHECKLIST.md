# Submission checklist

## Apply package and verify
- Back up/commit your current local work. Inspect the ZIP contents; it overwrites only the five named documentation/requirements files and adds docs/evidence. Preserve any useful student-authored documentation from old copies. It does not replace ML implementation modules.
- `python -m pip install -r requirements.txt`; `python -m unittest discover -s tests`. Save your own run output. The bundled 193-test log is from a reconstructed repository, not your local checkout.
- Run `python tools/audit_ai_attribution.py` to list missing markers. Review `docs/SOURCE_AUDIT.md`; `python tools/audit_ai_attribution.py --apply-known` marks only byte-identical files from verified AI patch archives. Manually review altered/unverified files; `--apply PATH ...` marks explicitly confirmed paths. Keep your own precise contributions in ATTRIBUTION.md.
- Review `git status --short` and `git diff`; inspect large files and staged content. Add ignore rules below to your existing `.gitignore` without replacing it. `.gitignore` does not remove files already tracked. If secrets were committed, revoke/rotate them and consult Git history cleanup instructions; simply deleting the file is insufficient.

Suggested rules (merge, do not blindly overwrite):
```
.venv/
.env
.env.*
!.env.example
__pycache__/
*.pyc
.DS_Store
data/v42_sources/
datasets/
preferences/
runs/
*.sqlite3
*.safetensors
*.pt
*.bin
*.zip
experiments/evidence/
```
Keep private raw logs/ratings/checkpoints and source-derived data locally. `experiments/evidence/` is a private evidence folder; do not publish by default. For a private course repository, confirm permitted sharing and course access before selectively including evidence. If restricted files cannot be shared, provide approved redacted summaries or instructor-accessible private evidence. Figures and aggregate statistics can be separated after checking source terms; do not distribute raw plot excerpts or user-level ratings. Never upload your API key.

## Final deliverables
- [ ] Confirm actual Canvas course instructions/deadline, required video lengths, and whether private repository is allowed.
- [ ] Transfer 15 ML items to official self-assessment template, check evidence paths and avoid overlaps.
- [ ] Verify student attribution and personal reflection; edit drafts.
- [ ] Record demo (no code) and technical walkthrough (code and mechanism explanation); check actual durations and link permissions.
- [ ] Update README actual video URLs; replace placeholders only with real links.
- [ ] Optional hosted direct-only profile: deploy, test HTTPS/auth and a real bounded request, record URL and limitations. Full catalog local only. Do not claim deployed profile until verified.
- [ ] Check final repository includes code, tests, required docs, evidence approved for sharing, and requirements. Keep research alternatives documented, remove caches/large generated artifacts from submission view, not reproducibility evidence.
- [ ] Submit repository link and official self-assessment on Gradescope as directed; verify receipt yourself.

No account access was available to the assistant; it did not record videos, submit, or host a public endpoint. Course template and exact durations still need confirmation.
