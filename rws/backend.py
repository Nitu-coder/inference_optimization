"""Thin generation backend. VLLMBackend is used on Kaggle; tests use a fake backend with the same API."""
import os


class VLLMBackend:
    def __init__(self, model, tp=1, dtype="auto", max_model_len=16384, gpu_mem=0.92, seed=0, **llm_kwargs):
        from vllm import LLM
        # extra vLLM options (e.g. enforce_eager=True on T4) go through llm_kwargs
        self.llm = LLM(model=model, tensor_parallel_size=tp, dtype=dtype, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_mem, enable_prefix_caching=True, seed=seed,
                       trust_remote_code=True, **llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()

    def generate(self, prompt_ids_list, max_tokens, stop=None):
        """Greedy decode. Returns list of dicts: {token_ids, text, finish_reason}."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, stop=stop,
                            include_stop_str_in_output=True, skip_special_tokens=False)
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompt_ids_list], sp, use_tqdm=True)
        return [{"token_ids": list(o.outputs[0].token_ids), "text": o.outputs[0].text,
                 "finish_reason": o.outputs[0].finish_reason} for o in outs]


def pick_gpu_config():
    """Choose dtype / tensor-parallel size for the visible GPUs (Kaggle: T4 x2, P100, or L4/A100 elsewhere)."""
    import torch
    n = torch.cuda.device_count()
    if n == 0:
        raise RuntimeError("No GPU visible. In Kaggle: Settings -> Accelerator -> GPU T4 x2.")
    cc = torch.cuda.get_device_capability(0)
    mem_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    dtype = "bfloat16" if cc >= (8, 0) else "float16"   # T4/P100 have no bf16
    vllm_version = _vllm_version()
    if cc < (8, 0) and vllm_version and vllm_version < (0, 10):
        os.environ.setdefault("VLLM_USE_V1", "0")         # old vLLM on T4/P100: use the V0 engine
    # newer vLLM has only the V1 engine; on GPUs without FlashAttention support it picks a fallback backend
    tp = 1 if mem_gb >= 22 else min(2, n)                 # 7B in 16-bit needs ~15.5 GB of weights
    return {"dtype": dtype, "tp": tp, "n_gpus": n, "cc": cc, "mem_gb": round(mem_gb, 1), "vllm": vllm_version}


def _vllm_version():
    try:
        from importlib.metadata import version
        return tuple(int(x) for x in version("vllm").split(".")[:2])
    except Exception:
        return None
