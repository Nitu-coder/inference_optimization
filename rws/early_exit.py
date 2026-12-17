"""Step 2: online early exit for a reasoning listwise reranker ("Rank When Stable").

For every sliding window, all queries reason in lock-step chunks of `delta` tokens. After each chunk we *peek*:
append '</think><answer>' and decode only the first passage id (a few tokens, stop at ']'). When the top-1 passage
of two consecutive peeks agrees (and at least `min_peeks` peeks were made), the window stops thinking and the full
answer is decoded once from that point. Windows whose reasoning ends naturally first are finished as usual.

With prefix caching on, every chunk and every peek re-uses the cached prompt + reasoning, so a peek costs only the
tokens it writes. Resumable like stage A: progress is saved after every window round."""
import json, os, re, time
from .prompts import PROBE_SUFFIX, build_prompt, parse_permutation
from .data import save_json, load_json
from .rerank import window_schedule


def first_passage_id(text, n):
    """0-based id of the first passage in a peek such as '[12] > [3]' or '12]'; None if unreadable."""
    m = re.match(r"\s*\[?\s*(\d+)", text)
    if not m:
        return None
    i = int(m.group(1)) - 1
    return i if 0 <= i < n else None


def run_early_exit(backend, tokenizer, queries, corpus, runs, out_dir, *, w=20, s=10, max_len=512,
                   reasoning_maxlen=3072, delta=128, min_peeks=2, peek_max_tokens=6, answer_max_tokens=200,
                   log=print):
    """Writes out_dir/ee_traces.jsonl (one line per (query, window)) and out_dir/ee_state.json."""
    os.makedirs(out_dir, exist_ok=True)
    state_path, trace_path = f"{out_dir}/ee_state.json", f"{out_dir}/ee_traces.jsonl"
    qmap = {q["qid"]: q for q in queries}
    state = load_json(state_path) or {"done_windows": 0, "rankings": {q["qid"]: runs[q["qid"]] for q in queries},
                                      "round_seconds": []}
    suffix = tokenizer.encode(PROBE_SUFFIX, add_special_tokens=False)
    n = max(len(r) for r in state["rankings"].values())
    sched = window_schedule(n, w, s)
    for wi, (a, b) in enumerate(sched):
        if wi < state["done_windows"]:
            continue
        items = {}
        for qid, ranking in state["rankings"].items():
            if a >= len(ranking):
                continue
            wdocs = ranking[a:min(b, len(ranking))]
            prompt = build_prompt(tokenizer, qmap[qid]["query"], [corpus[d] for d in wdocs], max_len)
            items[qid] = {"wdocs": wdocs, "pids": tokenizer.encode(prompt, add_special_tokens=False), "out": [],
                          "mode": "think", "peeks": [], "peek_tokens": 0, "reasoning_tokens": None}
        log(f"window {wi + 1}/{len(sched)} [{a},{b}) : {len(items)} prompts")
        t0 = time.time()
        while True:
            think = [q for q, it in items.items() if it["mode"] == "think"]
            if not think:
                break
            outs = backend.generate([items[q]["pids"] + items[q]["out"] for q in think], max_tokens=delta)
            for q, o in zip(think, outs):
                it = items[q]
                it["out"] += o["token_ids"]
                text = tokenizer.decode(it["out"])
                if "</think>" in text or o["finish_reason"] == "stop":
                    it["mode"] = "done" if o["finish_reason"] == "stop" else "finish_natural"
                    it["reasoning_tokens"] = len(tokenizer.encode(text.split("</think>")[0], add_special_tokens=False))
                elif len(it["out"]) >= reasoning_maxlen:          # budget spent: force the answer (like a cap)
                    it["mode"], it["reasoning_tokens"], it["truncated"] = "finish_forced", len(it["out"]), True
            think = [q for q, it in items.items() if it["mode"] == "think"]
            if not think:
                break
            peeks = backend.generate([items[q]["pids"] + items[q]["out"] + suffix for q in think],
                                     max_tokens=peek_max_tokens, stop=["]"])
            for q, o in zip(think, peeks):
                it = items[q]
                it["peek_tokens"] += len(o["token_ids"])
                it["peeks"].append({"k": len(it["out"]), "top1": first_passage_id(o["text"], len(it["wdocs"]))})
                p = it["peeks"]
                if len(p) >= min_peeks and p[-1]["top1"] is not None and p[-1]["top1"] == p[-2]["top1"]:
                    it["mode"], it["reasoning_tokens"] = "finish_forced", len(it["out"])
        # finish every window that still needs its answer, in one batch
        fin = [q for q, it in items.items() if it["mode"] in ("finish_natural", "finish_forced")]
        if fin:
            reqs = [items[q]["pids"] + items[q]["out"] + (suffix if items[q]["mode"] == "finish_forced" else [])
                    for q in fin]
            outs = backend.generate(reqs, max_tokens=answer_max_tokens, stop=["</answer>"])
            for q, o in zip(fin, outs):
                it = items[q]
                it["answer_ids"] = o["token_ids"]
                it["answer_text"] = o["text"]
        dt = time.time() - t0
        with open(trace_path, "a") as f:
            for q, it in items.items():
                n_w = len(it["wdocs"])
                if it["mode"] == "finish_forced":
                    perm, stopped = parse_permutation(it["answer_text"], n_w, answer_only=True), True
                else:
                    full = tokenizer.decode(it["out"]) + it.get("answer_text", "")
                    perm, stopped = parse_permutation(full, n_w), False
                r = state["rankings"][q]
                state["rankings"][q] = r[:a] + [it["wdocs"][i] for i in perm] + r[a + n_w:]
                f.write(json.dumps({"qid": q, "win": wi, "start": a, "end": a + n_w, "window_docids": it["wdocs"],
                                    "stopped_early": stopped and not it.get("truncated", False),
                                    "truncated": it.get("truncated", False), "reasoning_tokens": it["reasoning_tokens"],
                                    "generated_tokens": len(it["out"]), "peek_tokens": it["peek_tokens"],
                                    "answer_tokens": len(it.get("answer_ids", [])), "peeks": it["peeks"],
                                    "perm": perm}) + "\n")
        state["done_windows"] = wi + 1
        state["round_seconds"].append(dt)
        save_json(state, state_path)
        n_stop = sum(it["mode"] == "finish_forced" for it in items.values())
        log(f"  done in {dt:.0f}s ; stopped early {n_stop}/{len(items)}")
    return state


def load_ee_traces(out_dir):
    recs = {}
    with open(f"{out_dir}/ee_traces.jsonl") as f:
        for line in f:
            r = json.loads(line)
            recs[(r["qid"], r["win"])] = r
    return list(recs.values())
