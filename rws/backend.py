"""Thin generation backend. VLLMBackend is used on Kaggle; tests use a fake backend with the same API."""
import os


class VLLMBackend:
    def __init__(self, model, tp=1, dtype="auto", max_model_len=16384, gpu_mem=0.92, seed=0, **llm_kwargs):
        from vllm import LLM
        # extra vLLM options (e.g. enforce_eager=True on T4) go through llm_kwargs
        llm_kwargs.setdefault("enable_prefix_caching", True)
        self.llm = LLM(model=model, tensor_parallel_size=tp, dtype=dtype, max_model_len=max_model_len,
                       gpu_memory_utilization=gpu_mem, seed=seed, trust_remote_code=True, **llm_kwargs)
        self.tokenizer = self.llm.get_tokenizer()

    def kv_capacity_tokens(self):
        """How many tokens fit in vLLM's KV cache (None if this vLLM version hides it)."""
        try:
            cc = self.llm.llm_engine.cache_config
            return int(cc.num_gpu_blocks * cc.block_size)
        except Exception:
            return None

    def generate(self, prompt_ids_list, max_tokens, stop=None):
        """Greedy decode. Returns list of dicts: {token_ids, text, finish_reason}."""
        from vllm import SamplingParams
        from vllm.inputs import TokensPrompt
        sp = SamplingParams(temperature=0.0, max_tokens=max_tokens, stop=stop,
                            include_stop_str_in_output=True, skip_special_tokens=False)
        outs = self.llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompt_ids_list], sp, use_tqdm=True)
        return [{"token_ids": list(o.outputs[0].token_ids), "text": o.outputs[0].text,
                 "finish_reason": o.outputs[0].finish_reason} for o in outs]


def pick_gpu_config(t4_prefix_caching=False):
    """Choose dtype / tensor-parallel size for the visible GPUs (Kaggle: T4 x2, P100, or L4/A100 elsewhere)."""
    import torch
    n = torch.cuda.device_count()
    if n == 0:
        raise RuntimeError("No GPU visible. In Kaggle: Settings -> Accelerator -> GPU T4 x2.")
    cc = torch.cuda.get_device_capability(0)
    mem_gb = torch.cuda.get_device_properties(0).total_memory / 2**30
    dtype = "bfloat16" if cc >= (8, 0) else "float16"   # T4/P100 have no bf16
    vllm_version = _vllm_version()
    if cc < (8, 0) and vllm_version and vllm_version < (0, 11):
        os.environ.setdefault("VLLM_USE_V1", "0")         # vLLM <= 0.10 on T4/P100: V0 engine + xformers
    # newer vLLM has only the V1 engine; on GPUs without FlashAttention support it picks a fallback backend
    tp = 1 if mem_gb >= 22 else min(2, n)                 # 7B in 16-bit needs ~15.5 GB of weights
    llm_kwargs = {}
    if cc < (8, 0):
        llm_kwargs["enforce_eager"] = True                # simplest, most robust mode on T4/P100
        # vLLM's prefix-caching prefill kernel (Triton) needs 96 KB of shared memory per block; T4 has 64 KB:
        # "out of resource: shared memory, Required: 98304, Hardware limit: 65536". Turn it off on these GPUs.
        # with t4_prefix_caching=True the caller has applied rws.t4_patch.patch_prefix_prefill_for_t4() first
        llm_kwargs["enable_prefix_caching"] = bool(t4_prefix_caching)
        if vllm_version and vllm_version >= (0, 30):
            # vLLM 0.3x warms up CuTeDSL kernels (H100/B200-only) at start-up, which imports `cutlass`
            # and crashes on T4. Turn those warm-ups off.
            llm_kwargs["kernel_config"] = {"enable_cutedsl_warmup": False, "enable_jit_warmup": False}
    return {"dtype": dtype, "tp": tp, "n_gpus": n, "cc": cc, "mem_gb": round(mem_gb, 1), "vllm": vllm_version,
            "llm_kwargs": llm_kwargs}


def _vllm_version():
    try:
        from importlib.metadata import version
        return tuple(int(x) for x in version("vllm").split(".")[:2])
    except Exception:
        return None


class HFBackend:
    """Plain Hugging Face transformers backend: nothing to install on Kaggle, works on T4 (fp16).
    Slower than vLLM, but peeks are cheap: each trace is prefilled once and every checkpoint is answered by
    cropping the KV cache back to that point (see probe_trace)."""

    def __init__(self, model, dtype="float16", batch_size=4, max_model_len=None, **_):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(model)
        kw = dict(device_map="auto", attn_implementation="sdpa")
        try:                                    # transformers >= 4.56 / 5.x call it `dtype`
            self.model = AutoModelForCausalLM.from_pretrained(model, dtype=getattr(torch, dtype), **kw)
        except TypeError:                       # older versions: `torch_dtype`
            self.model = AutoModelForCausalLM.from_pretrained(model, torch_dtype=getattr(torch, dtype), **kw)
        self.model.eval()
        self.batch_size = batch_size
        self.eos_ids = {i for i in [self.tokenizer.eos_token_id, self.tokenizer.convert_tokens_to_ids("<|im_end|>"),
                                    self.tokenizer.convert_tokens_to_ids("<|endoftext|>")] if isinstance(i, int) and i >= 0}
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else min(self.eos_ids)
        self.first_device = next(self.model.parameters()).device

    def _finish(self, ids, max_tokens, stop):
        """Trim at EOS / stop string, like vLLM does. Returns {token_ids, text, finish_reason}."""
        out = []
        for t in ids:
            if t in self.eos_ids:
                return {"token_ids": out, "text": self.tokenizer.decode(out), "finish_reason": "stop"}
            out.append(t)
            if stop:
                text = self.tokenizer.decode(out[-16:])
                if any(s in text for s in stop):
                    return {"token_ids": out, "text": self.tokenizer.decode(out), "finish_reason": "stop"}
        return {"token_ids": out, "text": self.tokenizer.decode(out),
                "finish_reason": "length" if len(out) >= max_tokens else "stop"}

    def generate(self, prompt_ids_list, max_tokens, stop=None):
        """Greedy, batched (left padding), longest prompts first. Halves the batch on out-of-memory."""
        torch = self.torch
        order = sorted(range(len(prompt_ids_list)), key=lambda i: -len(prompt_ids_list[i]))
        results = [None] * len(prompt_ids_list)
        bs, pos = self.batch_size, 0
        while pos < len(order):
            idx = order[pos:pos + bs]
            batch = [prompt_ids_list[i] for i in idx]
            L = max(len(p) for p in batch)
            input_ids = torch.tensor([[self.pad_id] * (L - len(p)) + p for p in batch], device=self.first_device)
            attn = torch.tensor([[0] * (L - len(p)) + [1] * len(p) for p in batch], device=self.first_device)
            try:
                with torch.inference_mode():
                    gen = self.model.generate(input_ids=input_ids, attention_mask=attn, max_new_tokens=max_tokens,
                                              do_sample=False, temperature=None, top_p=None, top_k=None,
                                              pad_token_id=self.pad_id, eos_token_id=list(self.eos_ids),
                                              stop_strings=stop, tokenizer=self.tokenizer if stop else None)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                if bs == 1:
                    raise
                bs = max(1, bs // 2)
                print(f"  out of memory -> batch size {bs}")
                continue
            for j, i in enumerate(idx):
                results[i] = self._finish(gen[j, L:].tolist(), max_tokens, stop)
            pos += len(idx)
            print(f"  generated {pos}/{len(order)}", end="\r")
        print()
        return results

    def generate_chunked_with_peeks(self, items, delta, agree_k, patience, reasoning_maxlen,
                                     answer_max_tokens, suffix_ids, top_ids_fn):
        """Online chunk + cheap-peek + continue, ONE persistent KV cache per sequence (no padding/batching
        across items -- sequences are processed one at a time). A peek appends `suffix_ids` on top of the
        current cache, decodes a few tokens, then `cache.crop()`s back to exactly where it was: the peek's
        own tokens never enter the reasoning trace that continues afterward, and -- unlike a fresh
        backend.generate() call per peek -- the prompt and every prior reasoning token are prefilled
        exactly once per sequence, not once per peek. This is the mechanism Phase 2's
        topadapt_top1_p2_d128 needed and didn't have: see docs/RWS_PROJECT_STATUS.md's Phase 2 section for
        why repeated reprefill (not peek token count, which was already minimal) ate its wall-clock win.

        Mutates each item dict in place to match _run_group's trace schema: out, mode, reasoning_tokens,
        peek_tokens, peeks, stopped_early, truncated, answer_ids, answer_text. `items` need only "pids"
        (prompt token ids) and "wdocs" (for top_ids_fn's document count).
        """
        from transformers import DynamicCache
        torch = self.torch
        device = self.first_device

        def forward_one(cache, token_id):
            out = self.model(input_ids=torch.tensor([[token_id]], device=device),
                             past_key_values=cache, use_cache=True, logits_to_keep=1)
            return int(out.logits[0, -1].argmax())

        for it in items:
            prompt_ids = it["pids"]
            cache = DynamicCache()
            out_ids, peeks_top = [], []
            peek_tokens = 0
            with torch.inference_mode():
                ids = torch.tensor([prompt_ids], device=device)
                out = None
                for c in range(0, ids.shape[1], 2048):
                    out = self.model(input_ids=ids[:, c:c + 2048], past_key_values=cache,
                                     use_cache=True, logits_to_keep=1)
                next_id = int(out.logits[0, -1].argmax())

                mode, truncated, stopped_early = "think", False, False
                while len(out_ids) < reasoning_maxlen:
                    budget = min(delta, reasoning_maxlen - len(out_ids))
                    chunk_hit_eos = False
                    for _ in range(budget):
                        out_ids.append(next_id)
                        if next_id in self.eos_ids:
                            chunk_hit_eos = True
                            break
                        next_id = forward_one(cache, next_id)
                    text = self.tokenizer.decode(out_ids)
                    if "</think>" in text or chunk_hit_eos:
                        mode = "done" if chunk_hit_eos else "finish_natural"
                        reasoning_tokens = len(self.tokenizer.encode(text.split("</think>")[0],
                                                                     add_special_tokens=False))
                        break
                    if len(out_ids) >= reasoning_maxlen:
                        mode, truncated, reasoning_tokens = "finish_forced", True, len(out_ids)
                        break

                    # cheap peek: cache currently reflects prompt + out_ids exactly (next_id is the
                    # model's prediction for the token after out_ids, not yet fed to the cache).
                    seq_len_before_peek = cache.get_seq_length()
                    peek_ids, peek_next, peek_hit_eos = [], None, False
                    for sid in suffix_ids:
                        peek_ids.append(sid)
                        peek_next = forward_one(cache, sid)
                    for _ in range(6 if agree_k == 1 else 6 * agree_k):
                        if peek_next in self.eos_ids:
                            peek_hit_eos = True
                            break
                        peek_ids.append(peek_next)
                        peek_next = forward_one(cache, peek_next)
                        if agree_k == 1 and self.tokenizer.decode([peek_ids[-1]]).strip().endswith("]"):
                            break
                    added = cache.get_seq_length() - seq_len_before_peek
                    if added:
                        cache.crop(-added)             # roll back: drop everything the peek appended
                    peek_tokens += len(peek_ids)
                    peek_text = self.tokenizer.decode(peek_ids[len(suffix_ids):])
                    top = top_ids_fn(peek_text, len(it["wdocs"]), agree_k)
                    peeks_top.append(top)
                    last = peeks_top[-patience:]
                    if len(last) == patience and last[0] is not None and all(t == last[0] for t in last):
                        mode, stopped_early, reasoning_tokens = "finish_forced", True, len(out_ids)
                        break
                else:
                    mode, truncated, reasoning_tokens = "finish_forced", True, len(out_ids)

                it["out"] = out_ids
                it["mode"] = mode
                it["reasoning_tokens"] = reasoning_tokens
                it["truncated"] = truncated
                it["stopped_early"] = stopped_early
                it["peek_tokens"] = it.get("peek_tokens", 0) + peek_tokens
                it["peeks"] = it.get("peeks", []) + [{"top": t} for t in peeks_top]

                if mode in ("finish_natural", "finish_forced"):
                    ans_ids, cur = [], next_id
                    if mode == "finish_forced":
                        for sid in suffix_ids:
                            ans_ids.append(sid)
                            cur = forward_one(cache, sid)
                    for _ in range(answer_max_tokens):
                        if cur in self.eos_ids:
                            break
                        ans_ids.append(cur)
                        text = self.tokenizer.decode(ans_ids[-16:])
                        if "</answer>" in text:
                            break
                        cur = forward_one(cache, cur)
                    start = len(suffix_ids) if mode == "finish_forced" else 0
                    it["answer_ids"] = ans_ids[start:]
                    it["answer_text"] = self.tokenizer.decode(ans_ids[start:])
            del cache

    def probe_trace(self, prompt_ids, out_ids, ks, suffix_ids, max_tokens, stop):
        """Answer every checkpoint k of one trace with a single prefill: run prompt + trace once, then for k in
        descending order crop the KV cache to prompt + k tokens, append the suffix and decode the answer greedily.
        Cropping to a shorter prefix is always valid, so the cache is never rebuilt."""
        torch = self.torch
        from transformers import DynamicCache
        P = len(prompt_ids)
        upto = max(ks)
        cache = DynamicCache()
        with torch.inference_mode():
            ids = torch.tensor([prompt_ids + out_ids[:upto]], device=self.first_device)
            # prefill in chunks to keep activation memory low on 16 GB cards
            for c in range(0, ids.shape[1], 2048):
                self.model(input_ids=ids[:, c:c + 2048], past_key_values=cache, use_cache=True, logits_to_keep=1)
            res = {}
            for k in sorted(ks, reverse=True):
                cache.crop(P + k)
                nxt = torch.tensor([suffix_ids], device=self.first_device)
                gen = []
                for _ in range(max_tokens):
                    logits = self.model(input_ids=nxt, past_key_values=cache, use_cache=True, logits_to_keep=1).logits
                    t = int(logits[0, -1].argmax())
                    gen.append(t)
                    if t in self.eos_ids or (stop and any(s in self.tokenizer.decode(gen[-16:]) for s in stop)):
                        break
                    nxt = torch.tensor([[t]], device=self.first_device)
                res[k] = self._finish(gen, max_tokens, stop)
        del cache
        return res
