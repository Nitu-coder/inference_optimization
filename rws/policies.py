"""Step 3: one runner for every reasoning-budget policy, so all conditions share the same code path.

Policies (see POLICIES / parse_policy):
  full                     think until the model stops on its own (cap: reasoning_maxlen tokens)
  fixed<K>                 think at most K tokens, then force the answer        (e.g. fixed256)
  topfull_low<K>           position budget: the top window [0,20) (it alone writes the final top-10) reasons fully;
                           every lower window reasons at most K tokens (K=0: answer at once, no thinking)
  adaptive_top<k>_p<P>_d<D> think in chunks of D tokens; after each chunk, peek at the interim top-k
                           (append '</think><answer>' and decode a few tokens); stop when the last P peeks
                           give the same ordered top-k                          (e.g. adaptive_top1_p2_d128)
  topadapt_top<k>_p<P>_d<D> Phase 2: topfull_low0's lower-window gate (confirmed -- see
                           results/step3/20261218-0706-position30q) + adaptive_top<k>_p<P>_d<D>'s stop rule
                           applied only inside the top window, instead of always spending its full budget.
                           Lower windows always get zero reasoning (topfull_low256 was worse on every axis,
                           so there is no K to tune there).

Why groups: step 2 sent all ~50 windows to vLLM in one call per chunk. They did not fit in the T4's KV cache,
so the prefix cache was evicted between calls and each 128-token chunk re-prefilled ~10k-token prompts,
which made early exit slower than full reasoning. Here, multi-call policies run in groups sized to the KV
cache (backend.kv_capacity_tokens()), so every chunk/peek/answer call re-uses the cached prompt and only
prefills the new tokens. The full policy is one call per window, so it gets all prompts at once (its best case).
Without prefix caching (group_for_cache=False) there is nothing to re-use, and groups only cost throughput: decoding on
T4 is memory-bound, so running 3 groups one after another takes ~3x the decode steps of one batch. Then every policy
sends all windows in one lock-step batch.

Output per policy directory: state.json (rankings, done_windows, window_seconds) and traces.jsonl
(one line per (query, window)). Resumable: a window is saved once all its groups are done."""
import json, os, re, time
from .prompts import PROBE_SUFFIX, build_prompt, parse_permutation
from .data import save_json, load_json
from .rerank import window_schedule

POLICIES = ["full", "adaptive_top1_p2_d128", "fixed256", "adaptive_top3_p2_d128", "fixed384"]


class TimeUp(Exception):
    """Raised at a window boundary when the run's deadline has passed (everything done so far is saved)."""


def parse_policy(name, reasoning_maxlen=3072):
    if name == "full":
        return {"name": name, "kind": "full", "delta": reasoning_maxlen}
    m = re.fullmatch(r"fixed(\d+)", name)
    if m:
        return {"name": name, "kind": "fixed", "delta": int(m.group(1))}
    m = re.fullmatch(r"topfull_low(\d+)", name)
    if m:
        return {"name": name, "kind": "position", "low": int(m.group(1)), "delta": reasoning_maxlen}
    m = re.fullmatch(r"adaptive_top(\d+)_p(\d+)_d(\d+)", name)
    if m:
        return {"name": name, "kind": "adaptive", "agree_k": int(m.group(1)), "patience": int(m.group(2)),
                "delta": int(m.group(3))}
    m = re.fullmatch(r"topadapt_top(\d+)_p(\d+)_d(\d+)", name)
    if m:
        return {"name": name, "kind": "position_adaptive", "agree_k": int(m.group(1)),
                "patience": int(m.group(2)), "delta": int(m.group(3))}
    raise ValueError(f"unknown policy name: {name!r}")


def top_ids(text, n, k):
    """First k passage ids (0-based) of a peek such as '[12] > [3] > [7]'; None if fewer than k valid, distinct ids."""
    ids = []
    for x in re.findall(r"\d+", text):
        i = int(x) - 1
        if not 0 <= i < n or i in ids:
            return None
        ids.append(i)
        if len(ids) == k:
            return ids
    return None


def make_groups(qids, prompt_lens, capacity, max_seqs, reserve):
    """Split qids into groups whose prompts + `reserve` generated tokens fit in 90% of the KV cache."""
    if not capacity:
        return [qids[i:i + max_seqs] for i in range(0, len(qids), max_seqs)]
    groups, cur, used = [], [], 0
    for q in qids:
        need = prompt_lens[q] + reserve
        if cur and (len(cur) >= max_seqs or used + need > 0.9 * capacity):
            groups.append(cur)
            cur, used = [], 0
        cur.append(q)
        used += need
    if cur:
        groups.append(cur)
    return groups


def _run_group(backend, tokenizer, items, pol, reasoning_maxlen, answer_max_tokens, suffix):
    """Reason / peek / answer for one group of windows, in lock-step. Mutates the item dicts."""
    if pol["kind"] == "fixed" and pol["delta"] == 0:              # no thinking at all: answer straight away
        for it in items:
            it["mode"], it["reasoning_tokens"], it["stopped_early"] = "finish_forced", 0, True
    elif pol["kind"] == "adaptive" and hasattr(backend, "generate_chunked_with_peeks"):
        # One persistent KV cache per sequence (backend.generate() below is stateless/batched instead):
        # every peek crops back to where it started, so the prompt and prior reasoning are prefilled once
        # per sequence, not once per peek. See generate_chunked_with_peeks' docstring.
        backend.generate_chunked_with_peeks(items, pol["delta"], pol["agree_k"], pol["patience"],
                                            reasoning_maxlen, answer_max_tokens, suffix, top_ids)
        return
    while True:
        think = [it for it in items if it["mode"] == "think"]
        if not think:
            break
        step = min(pol["delta"], reasoning_maxlen - min(len(it["out"]) for it in think))
        outs = backend.generate([it["pids"] + it["out"] for it in think], max_tokens=step)
        for it, o in zip(think, outs):
            it["out"] += o["token_ids"]
            text = tokenizer.decode(it["out"])
            if "</think>" in text or o["finish_reason"] == "stop":
                it["mode"] = "done" if o["finish_reason"] == "stop" else "finish_natural"
                it["reasoning_tokens"] = len(tokenizer.encode(text.split("</think>")[0], add_special_tokens=False))
            elif len(it["out"]) >= reasoning_maxlen:                 # hit the hard cap: force the answer
                it["mode"], it["reasoning_tokens"], it["truncated"] = "finish_forced", len(it["out"]), True
            elif pol["kind"] == "fixed":                              # budget spent: force the answer
                it["mode"], it["reasoning_tokens"], it["stopped_early"] = "finish_forced", len(it["out"]), True
        if pol["kind"] != "adaptive":
            continue
        think = [it for it in items if it["mode"] == "think"]
        if not think:
            break
        k = pol["agree_k"]
        peeks = backend.generate([it["pids"] + it["out"] + suffix for it in think],
                                 max_tokens=6 if k == 1 else 6 * k, stop=["]"] if k == 1 else None)
        for it, o in zip(think, peeks):
            it["peek_tokens"] += len(o["token_ids"])
            it["peeks"].append({"k": len(it["out"]), "top": top_ids(o["text"], len(it["wdocs"]), k)})
            last = [p["top"] for p in it["peeks"][-pol["patience"]:]]
            if len(last) == pol["patience"] and last[0] is not None and all(t == last[0] for t in last):
                it["mode"], it["reasoning_tokens"], it["stopped_early"] = "finish_forced", len(it["out"]), True
    fin = [it for it in items if it["mode"] in ("finish_natural", "finish_forced")]
    if fin:
        reqs = [it["pids"] + it["out"] + (suffix if it["mode"] == "finish_forced" else []) for it in fin]
        for it, o in zip(fin, backend.generate(reqs, max_tokens=answer_max_tokens, stop=["</answer>"])):
            it["answer_ids"], it["answer_text"] = o["token_ids"], o["text"]


def run_policy(backend, tokenizer, queries, corpus, runs, out_dir, policy, *, w=20, s=10, max_len=512,
               reasoning_maxlen=3072, answer_max_tokens=200, max_seqs=16, reserve=1024, group_for_cache=True,
               deadline=None, log=print):
    pol = parse_policy(policy, reasoning_maxlen)
    os.makedirs(out_dir, exist_ok=True)
    state_path, trace_path = f"{out_dir}/state.json", f"{out_dir}/traces.jsonl"
    qmap = {q["qid"]: q for q in queries}
    state = load_json(state_path) or {"policy": policy, "done_windows": 0, "window_seconds": [],
                                      "rankings": {q["qid"]: runs[q["qid"]] for q in queries}}
    suffix = tokenizer.encode(PROBE_SUFFIX, add_special_tokens=False)
    cap_fn = getattr(backend, "kv_capacity_tokens", None)
    capacity = cap_fn() if cap_fn else None
    sched = window_schedule(max(len(r) for r in state["rankings"].values()), w, s)
    for wi, (a, b) in enumerate(sched):
        if wi < state["done_windows"]:
            continue
        wpol = pol
        if pol["kind"] == "position":                               # top window full, lower windows capped
            wpol = (parse_policy("full", reasoning_maxlen) if wi == len(sched) - 1
                    else {"name": policy, "kind": "fixed", "delta": pol["low"]})
        elif pol["kind"] == "position_adaptive":                     # top window adaptive, lower windows zero
            wpol = ({"name": policy, "kind": "adaptive", "agree_k": pol["agree_k"],
                      "patience": pol["patience"], "delta": pol["delta"]} if wi == len(sched) - 1
                    else {"name": policy, "kind": "fixed", "delta": 0})
        if deadline and time.time() > deadline:
            raise TimeUp(f"{policy}: deadline reached before window {wi + 1}")
        items = {}
        for qid, ranking in state["rankings"].items():
            if a >= len(ranking):
                continue
            wdocs = ranking[a:min(b, len(ranking))]
            prompt = build_prompt(tokenizer, qmap[qid]["query"], [corpus[d] for d in wdocs], max_len)
            items[qid] = {"qid": qid, "wdocs": wdocs, "pids": tokenizer.encode(prompt, add_special_tokens=False),
                          "out": [], "mode": "think", "peeks": [], "peek_tokens": 0, "reasoning_tokens": None}
        qids = list(items)
        if wpol["kind"] == "full" or not group_for_cache:
            groups = [qids]       # one lock-step batch: vLLM keeps as many sequences running as fit
        else:
            groups = make_groups(qids, {q: len(items[q]["pids"]) for q in qids}, capacity, max_seqs, reserve)
        t0 = time.time()
        for g in groups:
            _run_group(backend, tokenizer, [items[q] for q in g], wpol, reasoning_maxlen, answer_max_tokens, suffix)
        dt = time.time() - t0
        with open(trace_path, "a") as f:
            for q, it in items.items():
                n_w = len(it["wdocs"])
                if it["mode"] == "finish_forced":
                    perm = parse_permutation(it["answer_text"], n_w, answer_only=True)
                else:
                    perm = parse_permutation(tokenizer.decode(it["out"]) + it.get("answer_text", ""), n_w)
                r = state["rankings"][q]
                state["rankings"][q] = r[:a] + [it["wdocs"][i] for i in perm] + r[a + n_w:]
                f.write(json.dumps({
                    "qid": q, "win": wi, "start": a, "end": a + n_w, "window_docids": it["wdocs"], "policy": policy,
                    "prompt_tokens": len(it["pids"]), "end_mode": it["mode"],
                    "stopped_early": bool(it.get("stopped_early")), "truncated": bool(it.get("truncated")),
                    "reasoning_tokens": it["reasoning_tokens"], "generated_tokens": len(it["out"]),
                    "peek_tokens": it["peek_tokens"], "answer_tokens": len(it.get("answer_ids", [])),
                    "peeks": it["peeks"], "perm": perm,
                    "think_text": tokenizer.decode(it["out"]), "answer_text": it.get("answer_text", "")}) + "\n")
        state["done_windows"] = wi + 1
        state["window_seconds"].append(dt)
        save_json(state, state_path)
        n_stop = sum(bool(it.get("stopped_early")) for it in items.values())
        log(f"  [{policy}] window {wi + 1}/{len(sched)} [{a},{b}): {len(items)} prompts in {len(groups)} group(s), "
            f"{dt:.0f}s, stopped early {n_stop}/{len(items)}")
    return state


def load_policy_traces(out_dir):
    """Last record per (qid, win) wins (a window half-written before a crash and then redone is fine)."""
    recs = {}
    with open(f"{out_dir}/traces.jsonl") as f:
        for line in f:
            r = json.loads(line)
            recs[(r["qid"], r["win"])] = r
    return list(recs.values())
