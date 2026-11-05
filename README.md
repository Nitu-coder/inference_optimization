# inference_optimization

SIGIR 2027 PoC: **Rank When Stable**, training-free early exit for reasoning rerankers.
The idea and literature scan are in [`docs/sigir2027_idea.md`](docs/sigir2027_idea.md).

## Step 1: does the ranking settle before the reasoning ends? (Kaggle)
1. Upload `notebooks/rws_step1_kaggle.ipynb` to Kaggle. Settings: **GPU T4 x2**, **Internet on**.
2. Run all cells. The pilot uses 20 queries per domain (`MAX_QUERIES = 20`). Once the timing looks fine, set it to `None`.
3. Send back `/kaggle/working/rws_out.zip`. At minimum, send `all_summaries.json` and the `settle.png` files.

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
