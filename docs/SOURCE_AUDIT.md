# Source attribution audit

## Historical audit and remediation

The original V5.1 audit identified 69 Python, browser and test source files matching earlier AI-generated patch archives. Of these, 51 lacked an explicit attribution marker within the first 1,000 characters. The student subsequently ran the attribution utility with `--apply-known` to add markers to confirmed files. The original [source manifest](source_manifest.json) is retained as historical provenance: its hashes describe files before remediation and source relocation, not current release hashes.

## Final release check

The updated public-release ZIP was extracted, and the compatibility symlink `plotforge -> src/plotforge` was restored as recorded in Git. The following read-only audit was run from the extracted repository root:

```bash
python tools/audit_ai_attribution.py
```

Result: exit code 0, no output (no missing markers reported). The release contains 83 Python, JavaScript, HTML and CSS files across `src/plotforge/`, `tests/` and `tools/`. The audit checks the first 1,000 characters of each supported file for an explicit AI-related marker (`AI-generated`, `AI-assisted`, `AI-authored` or `ChatGPT`). This is a marker-presence check, not proof of independent authorship, exhaustive attribution accuracy or compliance with every course rule.

## Current layout and attribution

Source lives under `src/plotforge/`; the root symlink preserves existing launch commands. Historical versions and tests are retained for research evidence. [ATTRIBUTION.md](../ATTRIBUTION.md) describes the extent of ChatGPT-generated code, collaborative design, student-directed experimentation and human evaluation. Dataset and model provenance and restrictions are documented there and in [SETUP.md](../SETUP.md).

To repeat the marker audit, run the read-only command above from a clone. Review any reported files manually. Do not blindly apply historical hash-based remediation to modified source files. The original manifest is retained for provenance, not presented as a current checksum list.
