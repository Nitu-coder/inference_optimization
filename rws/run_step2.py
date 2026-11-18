"""Step 2 driver (runs in a fresh Python process on Kaggle): BM25 -> full reasoning -> early exit -> compare,
per BRIGHT subset. Writes everything under OUT and prints progress lines that end up in the Kaggle log.
Usage: python -m rws.run_step2 OUT [--no-prefix-caching] [--max-queries N] [--domains a,b,c] [--delta 128]"""
import argparse, json, os, sys, time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("VLLM_USE_V1", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--domains", default="biology,earth_science,economics")
    ap.add_argument("--delta", type=int, default=128)
    ap.add_argument("--model", default="liuwenhan/reasonrank-7B")
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)

    use_pc = not args.no_prefix_caching
    if use_pc:
        from rws.t4_patch import patch_prefix_prefill_for_t4
        log("T4 prefix-prefill patch:", patch_prefix_prefill_for_t4())
    from rws.backend import VLLMBackend, pick_gpu_config
    from rws.data import load_bright, bm25_topk, save_json, load_json
    from rws.rerank import run_full_reasoning, load_traces
    from rws.early_exit import run_early_exit, load_ee_traces
    from rws.compare import compare
    from rws.prompts import build_prompt

    cfg = pick_gpu_config(t4_prefix_caching=use_pc)
    log("gpu config:", cfg)
    W, S, DOC_MAXLEN, RMAX = 20, 10, 512, 3072
    backend = VLLMBackend(args.model, tp=cfg["tp"], dtype=cfg["dtype"], max_model_len=W * DOC_MAXLEN + RMAX + 1024,
                          gpu_mem=0.85, max_num_seqs=16, **cfg["llm_kwargs"])
    tok = backend.tokenizer
    # smoke test: the same long prompt twice exercises the prefix-cached prefill kernel
    p = tok.encode(build_prompt(tok, "what causes rain?", ["Rain forms when water vapour condenses."] * 20, 512),
                   add_special_tokens=False)
    o1, o2 = backend.generate([p], max_tokens=64), backend.generate([p + [tok.encode(" ")[0]]], max_tokens=8)
    log("smoke test ok:", repr(o1[0]["text"][:60]))
    open(f"{out}/SMOKE_OK", "w").write(json.dumps(cfg, default=str))

    results = load_json(f"{out}/step2_results.json") or {}
    for dom in args.domains.split(","):
        d = f"{out}/{dom}"
        os.makedirs(d, exist_ok=True)
        log(f"===== {dom} =====")
        queries, corpus = load_bright(dom, args.max_queries)
        runs = load_json(f"{d}/bm25.json")
        if runs is None:
            runs = bm25_topk(queries, corpus, 100)
            save_json(runs, f"{d}/bm25.json")
        log("-- full reasoning --")
        full = run_full_reasoning(backend, tok, queries, corpus, runs, d, w=W, s=S, max_len=DOC_MAXLEN,
                                  reasoning_maxlen=RMAX, log=log)
        log(f"-- early exit (delta={args.delta}) --")
        ee = run_early_exit(backend, tok, queries, corpus, runs, d, w=W, s=S, max_len=DOC_MAXLEN,
                            reasoning_maxlen=RMAX, delta=args.delta, log=log)
        res = compare(queries, runs, full, load_traces(d), ee, load_ee_traces(d))
        res["prefix_caching"], res["delta"] = use_pc, args.delta
        results[dom] = res
        save_json(results, f"{out}/step2_results.json")
        log(json.dumps({dom: res}, indent=1))
    log("ALL DONE")


if __name__ == "__main__":
    main()
