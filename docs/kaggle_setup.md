# Kaggle setup (T4 x2) — known-good install

Kaggle's image ships transformers 5.x / huggingface_hub 2.x, and recent vLLM (0.3x) needs cutlass (H100/B200 only).
So we use vLLM 0.10.2 (V0 engine, runs on T4) and put transformers 4.56.2 + huggingface_hub 0.36.2 in our own
folder (`/kaggle/working/pylibs`) that Python and vLLM's workers read first. Kaggle's own copies are left untouched.

## Cell 1 — install everything (once per fresh session; then Run → Restart & clear outputs)
This is the install that worked on Kaggle T4 x2 (read from the user's Kaggle notebook, 18 Nov 2026).
Note: `vllm==0.10.2` is installed *with* its dependencies (no `--no-deps`, no `-q`), so pip also installs
torch 2.8 and everything else vLLM needs.
```python
import os, sys, subprocess
LIB = "/kaggle/working/pylibs"
!rm -rf {LIB}
!pip install "vllm==0.10.2"
```
```python
import os, sys, subprocess
LIB = "/kaggle/working/pylibs"   # --upgrade + --target does NOT remove old dirs, hence the rm -rf above
!pip install --no-deps --target {LIB} \
    "huggingface_hub==0.36.2" "tokenizers==0.22.2" "transformers==4.56.2" "bm25s" "PyStemmer" 2>&1 | tail -2
env = dict(os.environ, PYTHONPATH=LIB)
cmd = ("import importlib.metadata as im; import transformers, huggingface_hub, tokenizers, vllm, bm25s, Stemmer; "
       "print('transformers', transformers.__version__, '| hub', huggingface_hub.__version__, "
       "'| tokenizers', tokenizers.__version__, '| vllm', vllm.__version__, '| bm25s', bm25s.__version__, "
       "'| PyStemmer', im.version('PyStemmer'))")
r = subprocess.run([sys.executable, "-c", cmd], env=env, capture_output=True, text=True)
print(r.stdout)
if r.returncode != 0:
    print("TEST FAILED"); print(r.stderr[-3000:])
```

## Cell 2 — after every restart: use our folder first, and check
```python
import os, sys
LIB = "/kaggle/working/pylibs"
sys.path.insert(0, LIB)
os.environ["PYTHONPATH"] = LIB + ":" + os.environ.get("PYTHONPATH", "")
import transformers, huggingface_hub, vllm, torch
print("transformers", transformers.__version__, "| hub", huggingface_hub.__version__, "| vllm", vllm.__version__)
print("GPUs:", torch.cuda.device_count())
from transformers import AutoTokenizer
t = AutoTokenizer.from_pretrained("liuwenhan/reasonrank-7B")
print("tokenizer OK:", hasattr(t, "all_special_tokens_extended"))
```
Expected: versions above, `GPUs: 2`, `tokenizer OK: True`.

## Cell 3 — get the code (JAX must stay off the GPU: bm25s imports JAX, which grabs ~11 GB of GPU 0)
Set `os.environ["JAX_PLATFORMS"] = "cpu"` and `os.environ["XLA_PYTHON_CLIENT_PREALLOCATE"] = "false"` before
cloning/importing (`import rws` also sets them).

## Model loading on T4 (vLLM 0.10.2)
`VLLM_USE_V1=0`, `VLLM_WORKER_MULTIPROC_METHOD=spawn`, `gpu_mem=0.85`, `max_num_seqs=32`; `pick_gpu_config()` adds
`enforce_eager=True` and `enable_prefix_caching=False` (Triton prefix-prefill kernel needs 96 KB smem, T4 has 64 KB).
