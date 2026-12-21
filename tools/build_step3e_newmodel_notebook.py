"""Builds notebooks/rws_step3e_newmodel_kaggle.ipynb: Phase 3b (generalization: a second listwise
reasoning reranker, same BRIGHT setup) with a smoke test gating the full run.

Unlike REASONRANK-7B (this project's main model), the new model's exact <think>/<answer> prompt
convention is NOT confirmed from its model card -- Rearank-7B (le723z/Rearank-7B) reasons-then-ranks
like ReasonRank, so the same prompt template is a reasonable first try, but if the model doesn't follow
it at a usable rate, the right move is to find that out on 3 queries / ~2 minutes, not after a multi-hour
run. The smoke test runs policy "full" on 3 queries of one domain and aborts (raises, no GPU hours wasted
on the main run) if fewer than 70% of windows produce a parseable <answer> span.

Run: python tools/build_step3e_newmodel_notebook.py [MODEL] [NOTEBOOK_NAME]
  e.g. python tools/build_step3e_newmodel_notebook.py le723z/Rearank-7B rws_step3e_rearank_kaggle"""
import json, pathlib, sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL = sys.argv[1] if len(sys.argv) > 1 else "le723z/Rearank-7B"
NBNAME = sys.argv[2] if len(sys.argv) > 2 else "rws_step3e_newmodel_kaggle"
MODULES = ["__init__.py", "prompts.py", "data.py", "metrics.py", "backend.py", "rerank.py", "early_exit.py",
           "compare.py", "t4_patch.py", "policies.py", "evaluate.py", "run_step3.py"]


def md(s): return {"cell_type": "markdown", "metadata": {}, "source": s.strip("\n").splitlines(True)}
def code(s): return {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": s.strip("\n").splitlines(True)}


cells = [md(f"""
# Rank When Stable — Step 3e: Phase 3b generalization ({MODEL})
Same setup as `topfull_low0`'s confirmed BRIGHT result (Phase 1.5), but with a different listwise reasoning
reranker instead of ReasonRank-7B, to separate "ReasonRank-specific" from "BRIGHT-specific" (Phase 3a already
showed the position budget does NOT generalize unconditionally to TREC DL).

**This model's exact `<think>`/`<answer>` prompt convention is not confirmed from its card**, so a smoke test
(3 queries, policy `full` only) runs first and the main run only proceeds if it parses at a usable rate --
see `results/step3/` FINDINGS files for every phase's provenance if you're reading this cold.
Policies: `full`, `topfull_low0` (the confirmed method, unchanged). 30 queries x 3 BRIGHT domains if the smoke
test passes. Results: `/kaggle/working/rws3_out`.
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
# 2) smoke test: policy "full" on 3 biology queries only. Confirms {MODEL} actually follows the
#    <think>...</think><answer>...</answer> convention rws/prompts.py assumes (copied from ReasonRank's
#    training format) before committing the full run's GPU hours to an unconfirmed prompt template.
import os, sys, tempfile, json
sys.path.insert(0, "/tmp/pylibs"); sys.path.insert(0, "/tmp/rws_code")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("VLLM_USE_V1", "0")
from rws.data import load_bright, bm25_topk
from rws.backend import VLLMBackend, pick_gpu_config
from rws.policies import run_policy, load_policy_traces

cfg = pick_gpu_config(t4_prefix_caching=False)
print("gpu config:", cfg)
backend = VLLMBackend("{MODEL}", tp=cfg["tp"], dtype=cfg["dtype"], max_model_len=20 * 512 + 3072 + 1024,
                      gpu_mem=0.85, max_num_seqs=32, **cfg["llm_kwargs"])
tok = backend.tokenizer
queries, corpus = load_bright("biology", 3)
runs = bm25_topk(queries, corpus, 100)
d = tempfile.mkdtemp()
run_policy(backend, tok, queries, corpus, runs, d, "full", w=20, s=10, max_len=512, max_seqs=32,
          group_for_cache=False, log=print)
traces = load_policy_traces(d)
n_total = len(traces)
n_valid = sum(1 for t in traces if "<answer>" in t["think_text"] or "<answer>" in t.get("answer_text", ""))
rate = n_valid / n_total if n_total else 0.0
print(f"SMOKE TEST: {{n_valid}}/{{n_total}} windows produced a parseable <answer> span (rate {{rate:.0%}})")
for t in traces[:2]:
    print("--- sample output (first 400 chars) ---")
    print((t["think_text"] + t.get("answer_text", ""))[:400])
if rate < 0.7:
    raise SystemExit(f"Smoke test failed: {{rate:.0%}} < 70% -- {MODEL} likely does not follow the "
                     f"<think>/<answer> template rws/prompts.py assumes. Aborting before the full run; "
                     f"check the sample output above and rws/prompts.py's SYSTEM_PROMPT_REASONING.")
print("SMOKE TEST PASSED -- proceeding to the full run.")
"""),
code(f"""
# 3) smoke test passed: run in a fresh Python process, same as every other Step 3 notebook.
import subprocess, os, sys
OUT = "/kaggle/working/rws3_out"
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
    cmd = [sys.executable, "-u", "-m", "rws.run_step3", OUT, "--max-queries", "30",
           "--deadline", str(DEADLINE), "--model", "{MODEL}"] + extra
    print(">>>", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd="/kaggle/working")
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()
rc = run(["--no-prefix-caching", "--policies", "full,topfull_low0"])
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
    c["id"] = f"cell-{i:02d}"
nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                   "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}
out = ROOT / "notebooks" / f"{NBNAME}.ipynb"
out.write_text(json.dumps(nb, indent=1))
print("wrote", out, len(cells), "cells, model =", MODEL)
