"""Stage B ("peek"): for each saved trace, cut the reasoning after k tokens, force '</think><answer>', and
decode the interim ranking. Done offline on stored traces, so one full run gives the whole curve."""
import json, os
from .prompts import PROBE_SUFFIX, parse_permutation


def think_span(tokenizer, out_ids, out_text):
    """(think_start, think_end) as token indices: tokens [think_start, think_end) are the reasoning body.
    think_start is just after '<think>'; think_end is where '</think>' begins, or len(out_ids) if the model never
    closed it (hit the length cap)."""
    def n_tokens_covering(char_pos):
        """Largest i such that decode(out_ids[:i]) has at most char_pos characters."""
        lo, hi = 0, len(out_ids)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(tokenizer.decode(out_ids[:mid])) <= char_pos:
                lo = mid
            else:
                hi = mid - 1
        return lo
    full = tokenizer.decode(out_ids)              # positions are measured on the decoded token stream
    i = full.find("<think>")
    think_start = n_tokens_covering(i + len("<think>")) if i >= 0 else 0
    j = full.find("</think>")
    think_end = n_tokens_covering(j) if j >= 0 else len(out_ids)
    return think_start, max(think_end, think_start)


def checkpoints(think_start, think_end, delta):
    """Token cut points: 0 extra tokens (= no-think), then every `delta` tokens, and finally the full trace."""
    ks = list(range(think_start, think_end, delta))
    if not ks or ks[-1] != think_end:
        ks.append(think_end)
    return ks


def run_probes(backend, tokenizer, traces, out_dir, *, delta=256, answer_max_tokens=200, chunk=200, log=print):
    """Writes out_dir/probes.jsonl: one line per trace with every checkpoint's interim permutation."""
    path = f"{out_dir}/probes.jsonl"
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                done.add((r["qid"], r["win"]))
    suffix_ids = tokenizer.encode(PROBE_SUFFIX, add_special_tokens=False)
    todo = [t for t in traces if (t["qid"], t["win"]) not in done]
    log(f"probing {len(todo)} traces (delta={delta}); {len(done)} already done")
    if hasattr(backend, "probe_trace"):           # HF backend: one prefill per trace, KV-cache cropping per peek
        chunk = 1
    for c in range(0, len(todo), chunk):
        part = todo[c:c + chunk]
        if hasattr(backend, "probe_trace"):
            t = part[0]
            ts, te = think_span(tokenizer, t["out_ids"], t["out_text"])
            ks = checkpoints(ts, te, delta)
            outs = backend.probe_trace(t["prompt_ids"], t["out_ids"], ks, suffix_ids, answer_max_tokens, ["</answer>"])
            n = len(t["window_docids"])
            pr = {k: {"perm": parse_permutation(outs[k]["text"], n, answer_only=True),
                      "ans_tokens": len(outs[k]["token_ids"])} for k in ks}
            with open(path, "a") as f:
                f.write(json.dumps({"qid": t["qid"], "win": t["win"], "start": t["start"], "end": t["end"],
                                    "think_start": ts, "think_end": te, "total_out": len(t["out_ids"]),
                                    "truncated": t["finish_reason"] == "length", "final_perm": t["perm"],
                                    "probes": [{"k": k, **pr[k]} for k in ks]}) + "\n")
            if (c + 1) % 10 == 0 or c + 1 == len(todo):
                log(f"  probed {c + 1}/{len(todo)}")
            continue
        reqs, owners = [], []
        meta = []
        for ti, t in enumerate(part):
            ts, te = think_span(tokenizer, t["out_ids"], t["out_text"])
            ks = checkpoints(ts, te, delta)
            meta.append((ts, te, ks))
            for k in ks:
                reqs.append(t["prompt_ids"] + t["out_ids"][:k] + suffix_ids)
                owners.append((ti, k))
        outs = backend.generate(reqs, max_tokens=answer_max_tokens, stop=["</answer>"])
        per = [dict() for _ in part]
        for (ti, k), o in zip(owners, outs):
            n = len(part[ti]["window_docids"])
            per[ti][k] = {"perm": parse_permutation(o["text"], n, answer_only=True), "ans_tokens": len(o["token_ids"])}
        with open(path, "a") as f:
            for t, (ts, te, ks), pr in zip(part, meta, per):
                f.write(json.dumps({"qid": t["qid"], "win": t["win"], "start": t["start"], "end": t["end"],
                                    "think_start": ts, "think_end": te, "total_out": len(t["out_ids"]),
                                    "truncated": t["finish_reason"] == "length",
                                    "final_perm": t["perm"],
                                    "probes": [{"k": k, **pr[k]} for k in ks]}) + "\n")
        log(f"  probed {min(c + chunk, len(todo))}/{len(todo)}")


def load_probes(out_dir):
    recs = {}
    with open(f"{out_dir}/probes.jsonl") as f:
        for line in f:
            r = json.loads(line)
            recs[(r["qid"], r["win"])] = r
    return list(recs.values())
