"""Step 3 driver (fresh Python process on Kaggle): per BRIGHT subset, BM25 top-100, then every policy in
rws.policies.POLICIES (full reasoning, fixed budgets, adaptive early exit), then a paired evaluation.

Output layout (OUT = /kaggle/working/rws3_out):
  OUT/SMOKE_OK                      gpu config, written once the model loads and the smoke test passes
  OUT/config.json                   run settings
  OUT/results.json                  {domain: evaluation} for every domain whose policies all finished
  OUT/<domain>/bm25_top100.json     first-stage run
  OUT/<domain>/<policy>/state.json  final rankings, done_windows, window_seconds
  OUT/<domain>/<policy>/traces.jsonl one record per (query, window)
  OUT/<domain>/evaluation.json      the same as results.json[domain], also written for partial domains
  OUT/STATUS                        ALL_DONE, or TIME_UP and where it stopped

Usage: python -m rws.run_step3 OUT [--max-queries 30] [--domains a,b] [--policies p1,p2] [--deadline EPOCH]
       [--benchmark bright|trec_dl]  (trec_dl: --domains are years, e.g. "2019,2020"; first stage is
       the track's own official BM25 baseline run, not a self-built index; qrels are graded 0-3)"""
import argparse, json, os, time

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("VLLM_USE_V1", "0")
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

W, S, DOC_MAXLEN, RMAX = 20, 10, 512, 3072


def main():
    from rws.policies import POLICIES
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--no-prefix-caching", action="store_true")
    ap.add_argument("--max-queries", type=int, default=30)
    ap.add_argument("--domains", default="biology,earth_science,economics")
    ap.add_argument("--benchmark", choices=["bright", "trec_dl"], default="bright")
    ap.add_argument("--policies", default=",".join(POLICIES))
    ap.add_argument("--deadline", type=float, default=None, help="unix time after which no new window starts")
    ap.add_argument("--max-num-seqs", type=int, default=None, help="default: 32 without prefix caching, else 16")
    ap.add_argument("--model", default="liuwenhan/reasonrank-7B")
    ap.add_argument("--backend", choices=["vllm", "hf"], default="vllm",
                    help="hf: HFBackend, one real persistent KV cache per sequence (generate_chunked_with_peeks) "
                         "-- only this backend can run adaptive/topadapt policies without vLLM's reprefill cost")
    args = ap.parse_args()
    out = args.out
    os.makedirs(out, exist_ok=True)
    log = lambda *a: print(time.strftime("%H:%M:%S"), *a, flush=True)
    policies = args.policies.split(",")
    assert policies[0] == "full", "full must run first: the other policies are compared with it"

    from rws.data import load_bright, bm25_topk, load_trec_dl, save_json, load_json
    from rws.policies import run_policy, load_policy_traces, TimeUp
    from rws.evaluate import evaluate_domain
    from rws.prompts import build_prompt

    model_path = args.model
    if model_path.startswith("ms://"):                 # e.g. ms://lwhlwh/reasonrank-8B: Qwen3-8B, HF-hub only
        from modelscope import snapshot_download        # has a ModelScope release, not a Hugging Face one
        model_path = snapshot_download(model_path[len("ms://"):])
        log("downloaded from modelscope to", model_path)

    use_pc = not args.no_prefix_caching and args.backend == "vllm"
    max_seqs = args.max_num_seqs or (16 if use_pc else 32)
    group_for_cache = args.backend == "vllm" and use_pc
    if args.backend == "hf":
        from rws.backend import HFBackend
        cfg = {"backend": "hf"}
        log("gpu config:", cfg)
        backend = HFBackend(model_path, dtype="float16", batch_size=max_seqs)
    else:
        if use_pc:
            from rws.t4_patch import patch_prefix_prefill_for_t4
            log("T4 prefix-prefill patch:", patch_prefix_prefill_for_t4())
        from rws.backend import VLLMBackend, pick_gpu_config
        cfg = pick_gpu_config(t4_prefix_caching=use_pc)
        log("gpu config:", cfg)
        backend = VLLMBackend(model_path, tp=cfg["tp"], dtype=cfg["dtype"], max_model_len=W * DOC_MAXLEN + RMAX + 1024,
                              gpu_mem=0.85, max_num_seqs=max_seqs, **cfg["llm_kwargs"])
    tok = backend.tokenizer
    cap = getattr(backend, "kv_capacity_tokens", lambda: None)()
    log("KV cache capacity (tokens):", cap)
    p = tok.encode(build_prompt(tok, "what causes rain?", ["Rain forms when water vapour condenses."] * 20, 512),
                   add_special_tokens=False)
    o1 = backend.generate([p], max_tokens=64)
    backend.generate([p + o1[0]["token_ids"]], max_tokens=8)        # exercises the prefix-cached prefill kernel
    log("smoke test ok:", repr(o1[0]["text"][:60]))
    open(f"{out}/SMOKE_OK", "w").write(json.dumps({**cfg, "kv_capacity_tokens": cap}, default=str))
    save_json({"model": args.model, "max_queries": args.max_queries, "domains": args.domains.split(","),
               "benchmark": args.benchmark, "policies": policies, "window": W, "stride": S,
               "doc_maxlen": DOC_MAXLEN, "reasoning_maxlen": RMAX, "prefix_caching": use_pc,
               "max_num_seqs": max_seqs, "gpu_mem": 0.85, "deadline": args.deadline, "backend": args.backend,
               "gpu": cfg}, f"{out}/config.json")

    results = load_json(f"{out}/results.json") or {}
    try:
        for dom in args.domains.split(","):
            d = f"{out}/{dom}"
            os.makedirs(d, exist_ok=True)
            log(f"===== {dom} =====")
            runs = load_json(f"{d}/bm25_top100.json")
            if args.benchmark == "trec_dl":
                queries, corpus, fresh_runs = load_trec_dl(dom, args.max_queries)
                if runs is None:
                    runs = fresh_runs
                    save_json(runs, f"{d}/bm25_top100.json")
            else:
                queries, corpus = load_bright(dom, args.max_queries)
                if runs is None:
                    runs = bm25_topk(queries, corpus, 100)
                    save_json(runs, f"{d}/bm25_top100.json")
            states, traces = {}, {}
            for pol in policies:
                log(f"-- {dom} / {pol} --")
                states[pol] = run_policy(backend, tok, queries, corpus, runs, f"{d}/{pol}", pol, w=W, s=S,
                                         max_len=DOC_MAXLEN, reasoning_maxlen=RMAX, max_seqs=max_seqs,
                                         group_for_cache=group_for_cache, deadline=args.deadline, log=log)
                traces[pol] = load_policy_traces(f"{d}/{pol}")
                ev = evaluate_domain(queries, runs, states, traces)
                save_json(ev, f"{d}/evaluation.json")
                log(f"   {pol}: " + json.dumps({k: v for k, v in ev["policies"][pol].items() if k != "stop_at_tokens"}))
            results[dom] = ev
            save_json(results, f"{out}/results.json")
            log(json.dumps({dom: ev}, indent=1))
        open(f"{out}/STATUS", "w").write("ALL_DONE\n")
        log("ALL DONE")
    except TimeUp as e:
        open(f"{out}/STATUS", "w").write(f"TIME_UP {e}\n")
        log("TIME UP:", e, "- everything finished so far is saved; rerun with the remaining --domains")


if __name__ == "__main__":
    main()
