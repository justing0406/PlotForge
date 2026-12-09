# V4.7 — Model capability pilot
Requires V4.5 already installed. No GPU. Uses the existing context45 prompt builder and Responses API wrapper without changing either. A reuses the six completed V4.5 mini baseline ideas; B uses pinned GPT-5.4 with minimal prompt and none effort; C adds context; D adds medium effort. All new calls default to 4096 output tokens. The stronger model is selectable via --model; a substitute must support explicit none and medium effort. Account access not verified. This is not a test of every latest model or of ChatGPT product parity.

Run from the repository root:

    python -m plotforge.capability47 run --max-calls 3 --output runs/v47_capability.json
    python -m plotforge.capability47 run --max-calls 15 --output runs/v47_capability.json
    python -m plotforge.capability47 report --run runs/v47_capability.json --output experiments/v47/summary.json
    python -m plotforge.capability47 blind --run runs/v47_capability.json --output experiments/v47/blind
    python -m plotforge.capability47 report --run runs/v47_capability.json --review experiments/v47/blind/review.csv --key experiments/v47/blind/private_key.json --output experiments/v47/human_report.json

Use --dry-run to validate baseline and planned call count without API requests. The baseline defaults to runs/v45_ideas.json; override with --baseline. The first three calls cover B/C/D on the same brief. The runner checkpoints before and after calls, skips all attempted IDs including errors/interrupted requests, and never silently retries. Use a new file for a fresh run or changed budget. Preserve failures. No API keys stored in output. Blind CSV contains completed nonempty outputs only; mark actual human ratings with rating_source=human. Creative potential 1–5 (fractional allowed); 4+ means worth developing. Originality and brief fit fields are available for qualitative/secondary annotation; current report aggregates creative potential only. Reports retain failure denominators and usage. Unknown usage on errors is not billed-cost evidence. Historical A is not randomized concurrently with new calls; one sample per brief, six briefs, familiar development prompts and subjective ratings limit inference. Different model defaults avoided by explicitly selecting none for B/C. No proof of creative superiority until rated. Do not reuse these development briefs as untouched final evaluation.

Five new mocked offline tests pass; dry run on actual supplied V4.5 file plans 18 calls. No paid calls or full historical regression suite run. AI-assisted implementation, to be disclosed in ATTRIBUTION.md.
