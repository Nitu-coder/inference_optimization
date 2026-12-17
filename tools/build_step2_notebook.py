"""Builds notebooks/rws_step2_kaggle.ipynb: a cell-free, run-top-to-bottom notebook for Kaggle background runs
("Save & Run All" or API push). It installs the known-good T4 stack, writes the tested rws/ package to disk, and runs
rws.run_step2 in a fresh Python process (so no kernel restart is needed after pip replaces torch).
Run: python tools/build_step2_notebook.py [MAX_QUERIES]"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAXQ = sys.argv[1] if len(sys.argv) > 1 else "50"
MODULES = ["__init__.py", "prompts.py", "data.py", "metrics.py", "backend.py", "rerank.py", "early_exit.py",
           "compare.py", "t4_patch.py", "run_step2.py"]


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


cells = [md(f"""
# Rank When Stable — Step 2: online early exit with 1-token peeks (background run)
ReasonRank-7B on BRIGHT (biology, earth_science, economics), {MAXQ} queries each, BM25 top-100, window 20 / step 10.
Per subset: full reasoning (baseline) → early exit (peek every 128 tokens, stop when two peeks agree on the top-1)
→ paired comparison (nDCG@10 with bootstrap CIs, decode tokens, wall-clock). Results: `/kaggle/working/rws2_out`.
"""),
code("""
# 1) install the known-good T4 stack (vLLM 0.10.2 with its deps; transformers 4.56.2 + hub 0.36.2 in our own folder)
import os, sys, subprocess
LIB = "/kaggle/working/pylibs"
!rm -rf {LIB}
!pip install -q "vllm==0.10.2" 2>&1 | tail -3
!pip install -q --no-deps --target {LIB} "huggingface_hub==0.36.2" "tokenizers==0.22.2" "transformers==4.56.2" "bm25s" "PyStemmer" 2>&1 | tail -2
r = subprocess.run([sys.executable, "-c", "import transformers, huggingface_hub, vllm, bm25s, torch; "
                    "print('transformers', transformers.__version__, '| hub', huggingface_hub.__version__, "
                    "'| vllm', vllm.__version__, '| torch', torch.__version__, '| gpus', torch.cuda.device_count())"],
                   env=dict(os.environ, PYTHONPATH=LIB), capture_output=True, text=True)
print(r.stdout, r.stderr[-2000:] if r.returncode else "")
"""),
code("import os; os.makedirs('/kaggle/working/code/rws', exist_ok=True)")]
for m in MODULES:
    cells.append(code(f"%%writefile /kaggle/working/code/rws/{m}\n" + (ROOT / "rws" / m).read_text()))
cells += [code(f"""
# 2) run in a fresh Python process; if the patched prefix-caching kernel fails before the smoke test passes,
#    retry once without prefix caching (slower peeks, so use delta=256)
import subprocess, os, sys
OUT = "/kaggle/working/rws2_out"
env = dict(os.environ, PYTHONPATH="/kaggle/working/pylibs:/kaggle/working/code", JAX_PLATFORMS="cpu",
           XLA_PYTHON_CLIENT_PREALLOCATE="false", VLLM_USE_V1="0", VLLM_WORKER_MULTIPROC_METHOD="spawn")
def run(extra):
    cmd = [sys.executable, "-u", "-m", "rws.run_step2", OUT, "--max-queries", "{MAXQ}"] + extra
    print(">>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/kaggle/working")
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()
rc = run([])
if rc != 0 and not os.path.exists(f"{{OUT}}/SMOKE_OK"):
    print("prefix caching failed on this GPU -> retrying without it", flush=True)
    rc = run(["--no-prefix-caching", "--delta", "256"])
print("exit code", rc)
"""),
code("""
import json, os
p = "/kaggle/working/rws2_out/step2_results.json"
print(json.dumps(json.load(open(p)), indent=1) if os.path.exists(p) else "no results file")
!cd /kaggle/working && rm -rf pylibs && zip -qr rws2_out.zip rws2_out && ls -lh rws2_out.zip
""")]
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / "rws_step2_kaggle.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells, max_queries =", MAXQ)
