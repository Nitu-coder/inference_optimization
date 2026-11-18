# Kaggle setup (T4 x2) — known-good install

Kaggle's image ships transformers 5.x / huggingface_hub 2.x, and recent vLLM (0.3x) needs cutlass (H100/B200 only).
So we use vLLM 0.10.2 (V0 engine, runs on T4) and put transformers 4.56.2 + huggingface_hub 0.36.2 in our own
folder (`/kaggle/working/pylibs`) that Python and vLLM's workers read first. Kaggle's own copies are left untouched.

## Cell 1 — install everything (once per fresh session; then Run → Restart & clear outputs)
```python
import os, sys, subprocess
LIB = "/kaggle/working/pylibs"
os.makedirs(LIB, exist_ok=True)
!pip install -q vllm==0.10.2 bm25s PyStemmer
!pip install --no-deps --target {LIB} --upgrade "transformers==4.56.2" "huggingface_hub==0.36.2" 2>&1 | tail -2
env = dict(os.environ, PYTHONPATH=LIB)
print(subprocess.run([sys.executable, "-c",
    "import transformers, huggingface_hub, vllm, bm25s; print('transformers', transformers.__version__, '| hub', huggingface_hub.__version__, '| vllm', vllm.__version__)"],
    env=env, capture_output=True, text=True).stdout or "TEST FAILED")
```
Expected: `transformers 4.56.2 | hub 0.36.2 | vllm 0.10.2`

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
