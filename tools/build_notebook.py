"""Builds notebooks/rws_step1_kaggle.ipynb from the rws/ package, so the notebook is self-contained on Kaggle
(no git clone needed) and stays in sync with the tested code. Run: python tools/build_notebook.py"""
import json, pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODULES = ["__init__.py", "prompts.py", "data.py", "metrics.py", "backend.py", "rerank.py", "probe.py", "analysis.py"]


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


cells = [md("""
# Rank When Stable — Step 1: does the ranking settle before the reasoning ends?

**Idea.** A reasoning reranker (ReasonRank-7B) thinks for ~1–3k tokens per window of 20 passages before it
outputs a ranking. We suspect the ranking is already decided at some point *x* in that reasoning, and everything
after *x* is wasted tokens. This notebook measures *x*.

**What it does**
1. **BM25** top-100 for BRIGHT queries (pure Python, no Java).
2. **Full run**: ReasonRank-7B sliding-window reranking (window 20, step 10, max 3072 reasoning tokens, greedy),
   exactly like the official repo. Saves every window's full reasoning trace.
3. **Peek**: for every trace, cut the reasoning every `DELTA` tokens, force `</think><answer>`, and read the
   interim ranking.
4. **Analysis**: for each window, the point after which the top-10 never changes again ("settle point"), what an
   online stop rule would have saved, and approximate nDCG@10.

**Go / no-go:** GO if the top-10 has settled by the halfway point of the reasoning in at least 50% of windows.

**Kaggle settings:** Accelerator = **GPU T4 x2**, Internet = **On**. Everything is saved under
`/kaggle/working/rws_out`, and the notebook can resume after a restart (see `RESUME_FROM`).
"""),
md("## 1. Install"),
code("""
# vLLM 0.8.5.post1 is the version ReasonRank was evaluated with, and it still supports T4 (V0 engine).
# If your Kaggle image already has a working vLLM from the other project, set VLLM_PIN = "" to skip it.
VLLM_PIN = "vllm==0.10.2"   # 0.3x imports cutlass (newer GPUs only) and crashes on T4 (use "" to keep a preinstalled one)
if VLLM_PIN:
    !pip install -q {VLLM_PIN}
!pip install -q bm25s PyStemmer
"""),
md("## 2. Code (written from the tested `rws/` package in the repo)"),
code("import os; os.makedirs('rws', exist_ok=True)")]

for m in MODULES:
    cells.append(code(f"%%writefile rws/{m}\n" + (ROOT / "rws" / m).read_text()))

cells += [
md("## 3. Config"),
code("""
MODEL = "liuwenhan/reasonrank-7B"
DOMAINS = ["biology", "earth_science", "economics"]   # BRIGHT subsets (~100 queries each)
MAX_QUERIES = 20          # PILOT: 20 queries first to time it. Set to None for the full subset.
TOP_K = 100               # BM25 candidates
WINDOW, STEP = 20, 10     # ReasonRank defaults
DOC_MAXLEN = 512          # ReasonRank uses 512 tokens per passage on BRIGHT
REASONING_MAXLEN = 3072   # ReasonRank default
DELTA = 256               # peek every DELTA reasoning tokens
OUT = "/kaggle/working/rws_out"
# To resume after a restart: add the previous run's output as an input dataset and point to it here,
# e.g. "/kaggle/input/rws-step1-run1/rws_out". Its files are copied to OUT, and finished windows are skipped.
RESUME_FROM = None

import os, shutil
os.makedirs(OUT, exist_ok=True)
if RESUME_FROM and os.path.exists(RESUME_FROM):
    shutil.copytree(RESUME_FROM, OUT, dirs_exist_ok=True)
    print("resumed from", RESUME_FROM)
"""),
md("## 4. Load the model"),
code("""
from rws.backend import VLLMBackend, pick_gpu_config
cfg = pick_gpu_config()
print(cfg)
max_model_len = WINDOW * DOC_MAXLEN + REASONING_MAXLEN + 1024     # ~14.4k tokens
os.environ["VLLM_WORKER_MULTIPROC_METHOD"] = "spawn"   # needed when the model is split over 2 GPUs
backend = VLLMBackend(MODEL, tp=cfg["tp"], dtype=cfg["dtype"], max_model_len=max_model_len, **cfg["llm_kwargs"])
tok = backend.tokenizer
"""),
md("## 5. Run: BM25 → full reasoning → peeks → analysis (per domain, resumable)"),
code("""
import json, time
from rws.data import load_bright, bm25_topk, save_json, load_json
from rws.rerank import run_full_reasoning, load_traces
from rws.probe import run_probes, load_probes
from rws.analysis import summarize, plot

all_summaries = {}
for dom in DOMAINS:
    d = f"{OUT}/{dom}"
    os.makedirs(d, exist_ok=True)
    print(f"===== {dom} =====")
    queries, corpus = load_bright(dom, MAX_QUERIES)
    runs = load_json(f"{d}/bm25.json")
    if runs is None:
        t0 = time.time(); runs = bm25_topk(queries, corpus, TOP_K); save_json(runs, f"{d}/bm25.json")
        print(f"BM25 done in {time.time()-t0:.0f}s")
    state = run_full_reasoning(backend, tok, queries, corpus, runs, d, w=WINDOW, s=STEP,
                               max_len=DOC_MAXLEN, reasoning_maxlen=REASONING_MAXLEN)
    traces = load_traces(d)
    run_probes(backend, tok, traces, d, delta=DELTA)
    summary, per_window = summarize(load_probes(d), traces, state["rankings"], queries, runs)
    summary["gen_seconds_full_run"] = state["gen_seconds"]
    save_json(summary, f"{d}/summary.json")
    with open(f"{d}/per_window.jsonl", "w") as f:
        for s in per_window:
            f.write(json.dumps({k: v for k, v in s.items() if k != "stop_perm"}) + "\\n")
    plot(per_window, summary, f"{d}/settle.png")
    all_summaries[dom] = summary
    print(json.dumps(summary, indent=1))
save_json(all_summaries, f"{OUT}/all_summaries.json")
"""),
md("## 6. Results at a glance"),
code("""
import pandas as pd
from IPython.display import Image, display
rows = []
for dom, s in all_summaries.items():
    r2 = s["rule"]["m=2"]
    rows.append({"domain": dom, "queries": s["n_queries"], "nDCG BM25": s["ndcg_bm25"], "nDCG full": s["ndcg_full"],
                 "nDCG stop(m=2)": r2["ndcg_approx"], "tokens saved": r2["decode_tokens_saved"],
                 "head correct": r2["head_correct"], "median settle frac": s["settle_frac_median"],
                 "settled by half": s["frac_windows_settled_by_half"], "settled at no-think": s["frac_windows_settled_at_nothink"],
                 "GO": s["GO"], "sanity": s["sanity_fullprobe_matches_final"]})
display(pd.DataFrame(rows).round(3))
for dom in all_summaries:
    display(Image(f"{OUT}/{dom}/settle.png"))
"""),
md("""
**How to read it**
- `sanity` should be close to 1. It checks that peeking at the *end* of the reasoning gives the model's real answer.
  If it is low, the peek format is off, so tell me before trusting anything else.
- `median settle frac` and `settled by half` answer the main question. GO = settled by half ≥ 0.5.
- `settled at no-think` is the share of windows where thinking didn't change the top-10 at all.
- `nDCG stop(m=2)` and `tokens saved` are a first estimate of the method. The real online version comes in step 2.
"""),
code("""
# Package everything to download, or "Save Version" the notebook so OUT becomes an output dataset.
!cd /kaggle/working && zip -qr rws_out.zip rws_out && ls -lh rws_out.zip
"""),
md("""
## 7. Push the results to GitHub
Needs a Kaggle secret named **`GITHUB_TOKEN`** (Add-ons → Secrets): a GitHub fine-grained token with
**Contents: Read and write** on `nitu-coder/inference_optimization`. Turn the secret on for this notebook.

Only small files are pushed: summaries, per-window stats, peeks (gzipped), final rankings, BM25 runs and plots.
The full traces (`traces.jsonl`, tens of MB) stay in `rws_out.zip` / the Kaggle output, because GitHub rejects files over 100 MB.
"""),
code("""
import subprocess, shutil, gzip, datetime, os
from kaggle_secrets import UserSecretsClient

REPO = "nitu-coder/inference_optimization"
BRANCH = "ccr-843ac4ae-bzq5d5"
RUN_NAME = datetime.datetime.utcnow().strftime("%Y%m%d-%H%M") + (f"-pilot{MAX_QUERIES}" if MAX_QUERIES else "-full")

token = UserSecretsClient().get_secret("GITHUB_TOKEN")
def git(*args, cwd="/kaggle/working/repo"):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(token, "***")      # never print the token
    print(out.strip())
    if r.returncode:
        raise RuntimeError("git " + args[0] + " failed")

shutil.rmtree("/kaggle/working/repo", ignore_errors=True)
git("clone", "--depth", "1", "--branch", BRANCH, f"https://x-access-token:{token}@github.com/{REPO}.git",
    "/kaggle/working/repo", cwd="/kaggle/working")
dest = f"/kaggle/working/repo/results/step1/{RUN_NAME}"
os.makedirs(dest, exist_ok=True)
for dom in all_summaries:
    src, dd = f"{OUT}/{dom}", f"{dest}/{dom}"
    os.makedirs(dd, exist_ok=True)
    for f in ["summary.json", "per_window.jsonl", "settle.png", "bm25.json", "state.json"]:
        if os.path.exists(f"{src}/{f}"):
            shutil.copy(f"{src}/{f}", dd)
    with open(f"{src}/probes.jsonl", "rb") as fi, gzip.open(f"{dd}/probes.jsonl.gz", "wb") as fo:
        shutil.copyfileobj(fi, fo)
shutil.copy(f"{OUT}/all_summaries.json", dest)
with open(f"{dest}/config.json", "w") as f:
    json.dump({"model": MODEL, "domains": DOMAINS, "max_queries": MAX_QUERIES, "top_k": TOP_K, "window": WINDOW,
               "step": STEP, "doc_maxlen": DOC_MAXLEN, "reasoning_maxlen": REASONING_MAXLEN, "delta": DELTA,
               "gpu": cfg}, f, indent=1, default=str)
!du -sh {dest}

git("config", "user.name", "kaggle-runner")
git("config", "user.email", "kaggle-runner@users.noreply.github.com")
git("add", "results")
git("commit", "-m", f"Step-1 results from Kaggle: {RUN_NAME}")
git("pull", "--rebase", "origin", BRANCH)     # in case the branch moved while this ran
git("push", "origin", f"HEAD:{BRANCH}")
print("pushed to", f"https://github.com/{REPO}/tree/{BRANCH}/results/step1/{RUN_NAME}")
"""),
]

nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "rws_step1_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells")
