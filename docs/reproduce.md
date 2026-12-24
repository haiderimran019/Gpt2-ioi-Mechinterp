# Run it again

Everything here runs on a CPU. The scripts download GPT-2 Small (about 550 MB) the first time.

```bash
pip install -r requirements-rerun.txt
```

| Command | What it does | Model needed |
|---|---|---|
| `python -m pytest tests` | Checks the code on a tiny random model, and the published tables against the saved values | no |
| `python scripts/new_prompts.py --saved` | Rebuilds the new-wording tables and figure from the saved values | no |
| `python scripts/extract_notebook_evidence.py` | Copies the notebook's stored numbers and figures into `results/` | no |
| `python scripts/build_site.py` | Builds the explorer page, `site/index.html` | no |
| `python scripts/build_paper_pdf.py` | Builds the PDF from `REPORT.md` | no |
| `python scripts/try_prompt.py "..." --answer Mary --other John` | Ranks the heads for one sentence of yours | yes |
| `python scripts/rerun.py` | The whole study plus the head and MLP pairs | yes |
| `python scripts/path_patch.py` | Path patching into the 12 strongest heads | yes |
| `python scripts/new_prompts.py` | Eight new sentence types and a control | yes |

The last three write over the files in `results/`. Add `--out some_folder` to keep the published ones.

On a GitHub Actions runner, `new_prompts.py` took 34 minutes, and `rerun.py` took about 50 minutes before a later change that skips unneeded work. To run one there, open the Actions tab, choose "Tests and re-run", and pick a script. The results come back as a download.

## Two sets of numbers for the original prompts

- **The original notebook** ran on a Tesla T4 with TransformerLens. Its printed outputs are stored, but its raw values are not. `requirements.txt` lists the versions it recorded.
- **The re-run** uses Hugging Face Transformers and plain PyTorch hooks on a CPU. It gives the same scores to within 0.0005 and saves every per-prompt value.

## Where things are

```text
ioi_activation_patching.ipynb   original notebook with its outputs
scripts/                        experiments and builders, one file each
results/                        every number and figure (see results/README.md)
tests/                          run on every change by GitHub Actions
site/                           explorer page: template.html is the source, index.html is built
REPORT.md, output/pdf/          the paper and its PDF
RESULTS.md                      the numbers in tables
LOG.md                          what was done and when, including corrections
literature/                     reading notes
```
