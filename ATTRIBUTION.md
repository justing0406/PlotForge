# Attribution — student review required before submission

## AI development tools
ChatGPT was used extensively as a collaborative development assistant across V1–V5.1 and for preparing the final submission documents. It generated substantial portions of Python implementation, browser HTML/CSS/JS, test suites, prompts, dataset tooling, and experimental analyses. The project is not represented as independently handwritten source code. AI also proposed algorithms and suggested experimental configurations. Existing source comments/docstrings identify AI-assisted code in many modules; the attribution audit checks remaining files. Retain any more specific attribution and add missing comments at the file, class, or function level in accordance with the course policy.

## Student contributions supported by the project conversation
The student provided the filmmaking objective and original Memory Motel development dialogue; challenged repetitive, sentimental or contrived ideas; ran the code locally, evaluated generated outputs, and supplied experimental logs; performed GPU adapter training; proposed open genre-level briefs, then cinematic device recombination and large same-genre source pools; and tested the live V5.1 pipeline including selecting a premise, giving creative direction, requesting revision, and exporting the session. These are design, experimentation and evaluation contributions, not a claim of independently writing each module.

## Concrete debugging and rework to discuss
- JSON parsing and strict length validation interrupted several early director runs; AI-generated hotfixes added targeted recovery, checkpoints and bounded budgets. Student reported actual errors and resumed experiments.
- Mini-model medium/high reasoning exhausted a 4,096-token output budget; the student ran tests at different reasoning settings and a larger budget, then the project shifted away from indiscriminately increasing inference compute.
- The small film library was inadequate for the final application; the student explicitly requested a large genre-matched catalog. The resulting V5.1 join and sampling system was built and exercised on the student's machine.
- A local server returned `Not found`; the workflow switched to port 8502 and V5.1 was subsequently verified in the browser.
- Human evaluation revealed that AI critic scores did not consistently track the student's preferences; the final studio leaves the decision to the human.

**Student action:** add specific code you personally modified (or explicitly say none), what you understood and verified, how you debugged errors, and any additional tools or external code you used. Check these statements against your actual experience. Do not claim a modification you did not make. Keep AI attribution for this submission package too.

## Data and models
- CMU Movie Summary Corpus: David Bamman, Brendan O'Connor, Noah A. Smith (2013), *Learning Latent Personas of Film Characters*, ACL. https://www.cs.cmu.edu/~ark/personas/ . Wikipedia plot summaries and Freebase metadata; Creative Commons Attribution-ShareAlike as stated by the corpus provider. Verify applicable license version and attribution/share-alike conditions before redistribution.
- MovieLens 32M: GroupLens, University of Minnesota. F. Maxwell Harper and Joseph A. Konstan (2015), *The MovieLens Datasets: History and Context*, ACM TiiS 5(4), DOI 10.1145/2827872. https://grouplens.org/datasets/movielens/32m/ and https://files.grouplens.org/datasets/movielens/ml-32m-README.html . Research-use conditions, acknowledgement, redistribution conditions and no commercial use without permission. GroupLens additionally advises seeking permission for public redistribution. No endorsement implied. Use of third-party API transmission and downstream artifacts must be reviewed separately.
- OpenAI API: GPT-5.4-mini and GPT-5.4 model snapshots as recorded in each run; `text-embedding-3-small`; https://platform.openai.com/docs/ . Model outputs are AI-generated. No proprietary weights accessed.
- Qwen/Qwen2.5-1.5B-Instruct and Qwen/Qwen2.5-7B-Instruct via Hugging Face, exact revisions in training logs. Review their model cards/licenses before redistributing weights. https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct and https://huggingface.co/Qwen/Qwen2.5-7B-Instruct .
- Python standard library, SQLite, OpenAI Python SDK, NumPy, scikit-learn, PyTorch, Transformers, PEFT, Accelerate, bitsandbytes, Matplotlib (submission figures). See requirement files and training logs for versions.
- Small V3.3/V4.9 film-reference and V2.3 technique libraries are AI-authored analytical representations; source URLs and partial/unverified status are retained. They are not transcripts, human-approved labels, or a representative cinema benchmark.
- Human ratings are the student's own judgments unless explicitly labeled AI; AI-generated auxiliary ratings must not be merged into human evaluation. The course rubric and Memory Motel dialogue were supplied by the student; not redistribute course material or private conversations publicly without permission.

## Research references
See `docs/TECHNICAL_OVERVIEW.md` for primary research links (Transformer, RAG, MMR, LoRA, QLoRA). These are conceptual connections, not claims of reproducing published benchmark results.
