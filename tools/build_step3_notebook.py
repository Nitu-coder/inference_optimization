"""Builds notebooks/rws_step3_kaggle.ipynb: a cell-free, run-top-to-bottom notebook for Kaggle background runs
("Save & Run All" or API push). It installs the known-good T4 stack, writes the tested rws/ package to disk, and runs
rws.run_step3 in a fresh Python process (so no kernel restart is needed after pip replaces torch).
Run: python tools/build_step3_notebook.py [MAX_QUERIES] [POLICIES] [NOTEBOOK_NAME] [BENCHMARK] [DOMAINS] [BACKEND]
  e.g. python tools/build_step3_notebook.py 30 full,topfull_low0,topfull_low256 rws_step3b_position_kaggle
  e.g. python tools/build_step3_notebook.py 0 full,topfull_low0 rws_step3d_trecdl_kaggle trec_dl 2019,2020
       (MAX_QUERIES 0 -> no --max-queries cap; trec_dl's 2019/2020 judged sets are already small: 43/54 queries)
  e.g. python tools/build_step3_notebook.py 30 full,topfull_low0,topadapt_top1_p2_d128 rws_step3f_hf_kaggle "" "" hf
       (BACKEND hf: HFBackend/generate_chunked_with_peeks instead of vLLM -- Option 2's real persistent-KV-cache
       retest of topadapt_*, see docs/RWS_PROJECT_STATUS.md's Phase 2 section. No vLLM install; needs only
       transformers+accelerate. Slower base throughput than vLLM, but no reprefill per chunk/peek.)"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MAXQ = sys.argv[1] if len(sys.argv) > 1 else "30"
POLS = sys.argv[2] if len(sys.argv) > 2 else ""          # empty: the runner's default POLICIES
NBNAME = sys.argv[3] if len(sys.argv) > 3 else "rws_step3_kaggle"
BENCHMARK = sys.argv[4] if len(sys.argv) > 4 else "bright"
DOMAINS = sys.argv[5] if len(sys.argv) > 5 else ""        # empty: the runner's own default domains
BACKEND = sys.argv[6] if len(sys.argv) > 6 else "vllm"
POL_TXT = ", ".join(f"`{p}`" for p in POLS.split(",")) if POLS else \
    "`full`, `adaptive_top1_p2_d128`, `fixed256`, `adaptive_top3_p2_d128`, `fixed384`"
MODULES = ["__init__.py", "prompts.py", "data.py", "metrics.py", "backend.py", "rerank.py", "early_exit.py",
           "compare.py", "t4_patch.py", "policies.py", "evaluate.py", "run_step3.py"]


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


cells = [md(f"""
# Rank When Stable — Step 3: adaptive early exit vs fixed budgets (background run)
ReasonRank-7B on {"TREC DL (" + (DOMAINS or "2019,2020") + ", graded qrels, the track's own official BM25 baseline run)" if BENCHMARK == "trec_dl" else "BRIGHT (biology, earth_science, economics)"}, {MAXQ if MAXQ != "0" else "all"} queries each, window 20 / step 10.
Policies per subset: {POL_TXT}
→ paired evaluation (nDCG@10 with bootstrap CIs, decode tokens, wall-clock). {"Backend: HFBackend -- one real, "
"persistent, crop-able KV cache per sequence (generate_chunked_with_peeks), so a peek or chunk boundary never "
"re-prefills the prompt/reasoning-so-far (Option 2's retest of the adaptive stop rule -- see "
"docs/RWS_PROJECT_STATUS.md's Phase 2 section for why vLLM's stateless per-call reprefill ate its wall-clock win)."
if BACKEND == "hf" else "Prefix caching off (faster on T4); up to 32 sequences at once."} No new window starts
after 11 h 15 min.
Results: `/kaggle/working/rws3_out` (see `rws/run_step3.py` for the file layout).
"""),
code(f"""
# 1) install the known-good T4 stack
import os, sys, subprocess, time
T_START = time.time()                      # the run's deadline is counted from here
LIB = "/tmp/pylibs"                        # outside /kaggle/working, so it never ends up in the notebook output
!rm -rf {{LIB}}
""" + (f"""!pip install -q "transformers==5.27.1" "accelerate" "torch" "bm25s" "PyStemmer"{' "ir_datasets"' if BENCHMARK == "trec_dl" else ''} 2>&1 | tail -5
r = subprocess.run([sys.executable, "-c", "import transformers, bm25s, torch; "
                    "print('transformers', transformers.__version__, "
                    "'| torch', torch.__version__, '| gpus', torch.cuda.device_count())"],
                   capture_output=True, text=True)
print(r.stdout, r.stderr[-2000:] if r.returncode else "")
""" if BACKEND == "hf" else f"""!pip install -q "vllm==0.10.2"{' "ir_datasets"' if BENCHMARK == "trec_dl" else ''} 2>&1 | tail -3
!pip install -q --no-deps --target {{LIB}} "huggingface_hub==0.36.2" "tokenizers==0.22.2" "transformers==4.56.2" "bm25s" "PyStemmer" 2>&1 | tail -2
r = subprocess.run([sys.executable, "-c", "import transformers, huggingface_hub, vllm, bm25s, torch; "
                    "print('transformers', transformers.__version__, '| hub', huggingface_hub.__version__, "
                    "'| vllm', vllm.__version__, '| torch', torch.__version__, '| gpus', torch.cuda.device_count())"],
                   env=dict(os.environ, PYTHONPATH=LIB), capture_output=True, text=True)
print(r.stdout, r.stderr[-2000:] if r.returncode else "")
""") + """"""),
code("import os; os.makedirs('/tmp/rws_code/rws', exist_ok=True)")]
for m in MODULES:
    cells.append(code(f"%%writefile /tmp/rws_code/rws/{m}\n" + (ROOT / "rws" / m).read_text()))
cells += [code(f"""
# 2) run in a fresh Python process.{" HFBackend: no prefix-caching flag needed (vLLM-only concept)." if BACKEND == "hf"
else " Prefix caching stays OFF on T4: with it on, every prompt (they all share the system prompt) goes through the"
" patched small-tile prefix-prefill kernel, which made prefill ~2.5x slower (see results/step3/20261119-prefixcache-partial)."}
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
env = dict(os.environ, PYTHONPATH="{"/tmp/rws_code" if BACKEND == "hf" else "/tmp/pylibs:/tmp/rws_code"}", JAX_PLATFORMS="cpu",
           XLA_PYTHON_CLIENT_PREALLOCATE="false", VLLM_USE_V1="0", VLLM_WORKER_MULTIPROC_METHOD="spawn")
def run(extra):
    cmd = [sys.executable, "-u", "-m", "rws.run_step3", OUT, "--max-queries", "{MAXQ}",
           "--deadline", str(DEADLINE)] + extra
    print(">>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/kaggle/working")
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()
rc = run({'["--backend", "hf"]' if BACKEND == "hf" else '["--no-prefix-caching"]'}{' + ["--policies", "' + POLS + '"]' if POLS else ''}{' + ["--benchmark", "' + BENCHMARK + '"]' if BENCHMARK != "bright" else ''}{' + ["--domains", "' + DOMAINS + '"]' if DOMAINS else ''})
print("exit code", rc)
"""),
code("""
import json, os
OUT = "/kaggle/working/rws3_out"
for f in ["STATUS", "results.json"]:
    p = f"{OUT}/{f}"
    print(f, ":", open(p).read() if os.path.exists(p) else "missing")
!cd /kaggle/working && zip -qr rws3_out.zip rws3_out && ls -lh rws3_out.zip
"""),
md("""
## Push the results to GitHub
Needs a Kaggle secret named **`GITHUB_TOKEN`** (Add-ons → Secrets): a GitHub fine-grained token with
**Contents: Read and write** on `nitu-coder/inference_optimization`. Turn the secret on for this notebook.

Traces (`traces.jsonl`) are gzipped before pushing -- they're the only files large enough to matter, and
GitHub rejects anything over 100 MB. Everything else (`state.json`, `evaluation.json`, `results.json`,
`config.json`, `bm25_top100.json`, `STATUS`) is pushed as-is. `rws3_out.zip` (above) stays the full backup
in the Kaggle output regardless -- this cell only pushes what's small enough for git.
"""),
code(f"""
import subprocess, shutil, gzip, glob, datetime, os
from kaggle_secrets import UserSecretsClient

REPO = "nitu-coder/inference_optimization"
BRANCH = "ccr-843ac4ae-bzq5d5"
RUN_NAME = datetime.datetime.utcnow().strftime("%Y%m%d-%H%M") + "-{'position' if 'topfull' in POLS else 'step3'}{MAXQ}q"

token = UserSecretsClient().get_secret("GITHUB_TOKEN")
def git(*args, cwd="/kaggle/working/repo"):
    r = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    out = (r.stdout + r.stderr).replace(token, "***")      # never print the token
    print(out.strip())
    if r.returncode:
        raise RuntimeError("git " + args[0] + " failed")

shutil.rmtree("/kaggle/working/repo", ignore_errors=True)
git("clone", "--depth", "1", "--branch", BRANCH, f"https://x-access-token:{{token}}@github.com/{{REPO}}.git",
    "/kaggle/working/repo", cwd="/kaggle/working")
dest = f"/kaggle/working/repo/results/step3/{{RUN_NAME}}"
os.makedirs(dest, exist_ok=True)
for f in ["config.json", "results.json", "STATUS"]:
    src = f"{{OUT}}/{{f}}"
    if os.path.exists(src):
        shutil.copy(src, dest)
for dom_dir in sorted(glob.glob(f"{{OUT}}/*/")):
    dom = os.path.basename(dom_dir.rstrip("/"))
    dd = f"{{dest}}/{{dom}}"
    os.makedirs(dd, exist_ok=True)
    for f in ["bm25_top100.json", "evaluation.json"]:
        if os.path.exists(f"{{dom_dir}}{{f}}"):
            shutil.copy(f"{{dom_dir}}{{f}}", dd)
    for pol_dir in sorted(glob.glob(f"{{dom_dir}}*/")):
        pol = os.path.basename(pol_dir.rstrip("/"))
        pd = f"{{dd}}/{{pol}}"
        os.makedirs(pd, exist_ok=True)
        if os.path.exists(f"{{pol_dir}}state.json"):
            shutil.copy(f"{{pol_dir}}state.json", pd)
        if os.path.exists(f"{{pol_dir}}traces.jsonl"):
            with open(f"{{pol_dir}}traces.jsonl", "rb") as fi, gzip.open(f"{{pd}}/traces.jsonl.gz", "wb") as fo:
                shutil.copyfileobj(fi, fo)
!du -sh {{dest}}

git("config", "user.name", "kaggle-runner")
git("config", "user.email", "kaggle-runner@users.noreply.github.com")
git("add", "results")
git("commit", "-m", f"Step 3 results from Kaggle: {{RUN_NAME}}")
git("pull", "--rebase", "origin", BRANCH)     # in case the branch moved while this ran
git("push", "origin", f"HEAD:{{BRANCH}}")
print("pushed to", f"https://github.com/{{REPO}}/tree/{{BRANCH}}/results/step3/{{RUN_NAME}}")
""")]
for i, c in enumerate(cells):
    c["id"] = f"cell-{i:02d}"          # nbformat >= 4.5 wants cell ids (else MissingIDFieldWarning)
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / f"{NBNAME}.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells, max_queries =", MAXQ, "| policies =", POLS or "default")
