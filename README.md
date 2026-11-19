# inference_optimization

SIGIR 2027 PoC: **Rank When Stable**, training-free early exit for reasoning rerankers.
The idea and literature scan are in [`docs/sigir2027_idea.md`](docs/sigir2027_idea.md).

## Step 1: does the ranking settle before the reasoning ends? (Kaggle)
1. Get the notebook onto Kaggle (see "Getting the notebook" below). Settings: **GPU T4 x2**, **Internet on**.
2. Add a Kaggle secret `GITHUB_TOKEN` and turn it on for the notebook. It should be a fine-grained GitHub token with *Contents: Read and write* on this repo.
3. Run all cells. The pilot uses 20 queries per domain (`MAX_QUERIES = 20`); for the full run, set it to `None`.
4. The last cell pushes the small result files to `results/step1/<run-name>/` on branch `ccr-843ac4ae-bzq5d5`.

### Getting the notebook
On your computer (the repo is private, so this needs the token):
```
curl -L -H "Authorization: token <YOUR_GITHUB_TOKEN>" \
  -o rws_step1_kaggle.ipynb \
  https://raw.githubusercontent.com/nitu-coder/inference_optimization/ccr-843ac4ae-bzq5d5/notebooks/rws_step1_kaggle.ipynb
```
Then in Kaggle: **Create → New Notebook → File → Import Notebook**, and upload the file.
Alternatively, link your GitHub account in Kaggle, use **File → Import Notebook → GitHub**, and pick
`notebooks/rws_step1_kaggle.ipynb` on that branch.

The notebook is generated from the tested `rws/` package, so edit the package and then rebuild the notebook:
```
python -m pytest -q tests          # CPU tests with a fake model
python tools/build_notebook.py     # regenerate the notebook
```

| File | What it does |
|---|---|
| `rws/prompts.py` | ReasonRank's exact prompt and answer parsing, plus the "peek" suffix |
| `rws/data.py` | BRIGHT loading and BM25 top-100 (bm25s) |
| `rws/rerank.py` | Full-reasoning sliding-window reranking that saves traces (resumable) |
| `rws/probe.py` | Cuts each trace every Δ tokens and reads the interim ranking |
| `rws/analysis.py` | Settle point, stop-rule simulation, approximate nDCG@10, go/no-go |

## Step 3: adaptive early exit vs fixed budgets

- Kaggle notebook: `notebooks/rws_step3_kaggle.ipynb`. Build it with `python tools/build_step3_notebook.py 30`. Accelerator: GPU T4 x2, Internet on.
- Driver: `python -m rws.run_step3 OUT --max-queries 30`.
- Policies are defined in `rws/policies.py`: `full`, `adaptive_top1_p2_d128`, `fixed256`, `adaptive_top3_p2_d128`, `fixed384`.
- Evaluation: `rws/evaluate.py`.
- Output layout:
  - `rws3_out/<domain>/<policy>/{state.json,traces.jsonl}`
  - `rws3_out/<domain>/evaluation.json`
  - `rws3_out/results.json`
  - `rws3_out/STATUS`
- Saved results go in `results/step3/<date>-30q/`.
