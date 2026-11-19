"""Builds notebooks/rws_step3_kaggle.ipynb: a cell-free, run-top-to-bottom notebook for Kaggle background runs
("Save & Run All" or API push). It installs the known-good T4 stack, writes the tested rws/ package to disk, and runs
rws.run_step3 in a fresh Python process (so no kernel restart is needed after pip replaces torch).
Run: python tools/build_step3_notebook.py [MAX_QUERIES] [POLICIES] [NOTEBOOK_NAME]
  e.g. python tools/build_step3_notebook.py 30 full,topfull_low0,topfull_low256 rws_step3b_position_kaggle"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAXQ = sys.argv[1] if len(sys.argv) > 1 else "30"
POLS = sys.argv[2] if len(sys.argv) > 2 else ""          # empty: the runner's default POLICIES
NBNAME = sys.argv[3] if len(sys.argv) > 3 else "rws_step3_kaggle"
POL_TXT = ", ".join(f"`{p}`" for p in POLS.split(",")) if POLS else \
    "`full`, `adaptive_top1_p2_d128`, `fixed256`, `adaptive_top3_p2_d128`, `fixed384`"
MODULES = ["__init__.py", "prompts.py", "data.py", "metrics.py", "backend.py", "rerank.py", "early_exit.py",
           "compare.py", "t4_patch.py", "policies.py", "evaluate.py", "run_step3.py"]


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


cells = [md(f"""
# Rank When Stable — Step 3: adaptive early exit vs fixed budgets (background run)
ReasonRank-7B on BRIGHT (biology, earth_science, economics), {MAXQ} queries each, BM25 top-100, window 20 / step 10.
Policies per subset: {POL_TXT}
→ paired evaluation (nDCG@10 with bootstrap CIs, decode tokens, wall-clock). Prefix caching off (faster on T4);
up to 32 sequences at once. No new window starts after 11 h 15 min.
Results: `/kaggle/working/rws3_out` (see `rws/run_step3.py` for the file layout).
"""),
code("""
# 1) install the known-good T4 stack (vLLM 0.10.2 with its deps; transformers 4.56.2 + hub 0.36.2 in our own folder)
import os, sys, subprocess, time
T_START = time.time()                      # the run's deadline is counted from here
LIB = "/tmp/pylibs"                        # outside /kaggle/working, so it never ends up in the notebook output
!rm -rf {LIB}
!pip install -q "vllm==0.10.2" 2>&1 | tail -3
!pip install -q --no-deps --target {LIB} "huggingface_hub==0.36.2" "tokenizers==0.22.2" "transformers==4.56.2" "bm25s" "PyStemmer" 2>&1 | tail -2
r = subprocess.run([sys.executable, "-c", "import transformers, huggingface_hub, vllm, bm25s, torch; "
                    "print('transformers', transformers.__version__, '| hub', huggingface_hub.__version__, "
                    "'| vllm', vllm.__version__, '| torch', torch.__version__, '| gpus', torch.cuda.device_count())"],
                   env=dict(os.environ, PYTHONPATH=LIB), capture_output=True, text=True)
print(r.stdout, r.stderr[-2000:] if r.returncode else "")
"""),
code("import os; os.makedirs('/tmp/rws_code/rws', exist_ok=True)")]
for m in MODULES:
    cells.append(code(f"%%writefile /tmp/rws_code/rws/{m}\n" + (ROOT / "rws" / m).read_text()))
cells += [code(f"""
# 2) run in a fresh Python process. Prefix caching stays OFF on T4: with it on, every prompt (they all share the
#    system prompt) goes through the patched small-tile prefix-prefill kernel, which made prefill ~2.5x slower
#    (see results/step3/20261119-prefixcache-partial).
import subprocess, os, sys
OUT = "/kaggle/working/rws3_out"
# resume: if an earlier run's output is attached as input (Add Input -> this notebook's previous version),
# copy it into place; the runner skips every window that is already saved
import glob, shutil
if not os.path.exists(f"{{OUT}}/config.json"):
    prev = sorted(glob.glob("/kaggle/input/**/rws3_out/config.json", recursive=True))
    if prev:
        shutil.copytree(os.path.dirname(prev[0]), OUT, dirs_exist_ok=True)
        print("resuming from", os.path.dirname(prev[0]), flush=True)
DEADLINE = T_START + 11.25 * 3600
env = dict(os.environ, PYTHONPATH="/tmp/pylibs:/tmp/rws_code", JAX_PLATFORMS="cpu",
           XLA_PYTHON_CLIENT_PREALLOCATE="false", VLLM_USE_V1="0", VLLM_WORKER_MULTIPROC_METHOD="spawn")
def run(extra):
    cmd = [sys.executable, "-u", "-m", "rws.run_step3", OUT, "--max-queries", "{MAXQ}",
           "--deadline", str(DEADLINE)] + extra
    print(">>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/kaggle/working")
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()
rc = run(["--no-prefix-caching"]{' + ["--policies", "' + POLS + '"]' if POLS else ''})
print("exit code", rc)
"""),
code("""
import json, os
OUT = "/kaggle/working/rws3_out"
for f in ["STATUS", "results.json"]:
    p = f"{OUT}/{f}"
    print(f, ":", open(p).read() if os.path.exists(p) else "missing")
!cd /kaggle/working && zip -qr rws3_out.zip rws3_out && ls -lh rws3_out.zip
""")]
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"          # nbformat >= 4.5 wants cell ids (else MissingIDFieldWarning)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / f"{NBNAME}.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells, max_queries =", MAXQ, "| policies =", POLS or "default")
