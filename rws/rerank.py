"""Stage A: full-reasoning sliding-window reranking with ReasonRank, saving every window's complete trace.
Resumable: progress is saved after every window round, so a Kaggle restart continues where it stopped."""
import json, os, time
from .prompts import build_prompt, parse_permutation
from .data import save_json, load_json


def window_schedule(n, w=20, s=10):
    """Back-to-front sliding windows, identical to RankGPT/ReasonRank (n=100,w=20,s=10 -> 9 windows)."""
    if n <= w:
        return [(0, n)]
    out, end, start = [], n, n - w
    while end > 0 and start + s != 0:
        start = max(start, 0)
        out.append((start, end))
        end -= s
        start -= s
    return out


def run_full_reasoning(backend, tokenizer, queries, corpus, runs, out_dir, *, w=20, s=10, max_len=512,
                       reasoning_maxlen=3072, log=print):
    """Writes  out_dir/traces.jsonl  (one line per (query, window)) and  out_dir/state.json."""
    os.makedirs(out_dir, exist_ok=True)
    state_path, trace_path = f"{out_dir}/state.json", f"{out_dir}/traces.jsonl"
    qmap = {q["qid"]: q for q in queries}
    state = load_json(state_path) or {"done_windows": 0, "rankings": {q["qid"]: runs[q["qid"]] for q in queries},
                                      "gen_seconds": 0.0, "round_seconds": []}
    n = max(len(r) for r in state["rankings"].values())
    sched = window_schedule(n, w, s)
    for wi, (a, b) in enumerate(sched):
        if wi < state["done_windows"]:
            continue
        batch = []
        for qid, ranking in state["rankings"].items():
            if a >= len(ranking):
                continue
            wdocs = ranking[a:min(b, len(ranking))]
            prompt = build_prompt(tokenizer, qmap[qid]["query"], [corpus[d] for d in wdocs], max_len)
            batch.append((qid, wdocs, tokenizer.encode(prompt, add_special_tokens=False)))
        log(f"window {wi + 1}/{len(sched)} [{a},{b}) : {len(batch)} prompts")
        t0 = time.time()
        outs = backend.generate([x[2] for x in batch], max_tokens=reasoning_maxlen + 100)
        dt = time.time() - t0
        with open(trace_path, "a") as f:
            for (qid, wdocs, pids), o in zip(batch, outs):
                perm = parse_permutation(o["text"], len(wdocs))
                new_window = [wdocs[i] for i in perm]
                r = state["rankings"][qid]
                state["rankings"][qid] = r[:a] + new_window + r[a + len(wdocs):]
                f.write(json.dumps({"qid": qid, "win": wi, "start": a, "end": a + len(wdocs), "window_docids": wdocs,
                                    "prompt_ids": pids, "out_ids": o["token_ids"], "out_text": o["text"],
                                    "finish_reason": o["finish_reason"], "perm": perm}) + "\n")
        state["done_windows"] = wi + 1
        state["gen_seconds"] += dt
        state.setdefault("round_seconds", []).append(dt)
        save_json(state, state_path)
        log(f"  done in {dt:.0f}s")
    return state


def load_traces(out_dir):
    """Last record per (qid, win) wins, so a window that was half-written before a crash and then redone is fine."""
    recs = {}
    with open(f"{out_dir}/traces.jsonl") as f:
        for line in f:
            r = json.loads(line)
            recs[(r["qid"], r["win"])] = r
    return list(recs.values())
