"""BRIGHT loading + BM25 first stage (pure Python via bm25s, no Java/Pyserini needed on Kaggle)."""
import json, os


def load_bright(domain: str, max_queries: int = None):
    from datasets import load_dataset
    ex = load_dataset("xlangai/BRIGHT", "examples", split=domain)
    docs = load_dataset("xlangai/BRIGHT", "documents", split=domain)
    queries = [{"qid": str(e["id"]), "query": e["query"],
                "gold": [str(g) for g in e["gold_ids"]],
                "excluded": [str(x) for x in e["excluded_ids"]]} for e in ex]
    if max_queries:
        queries = queries[:max_queries]
    corpus = {str(d["id"]): d["content"] for d in docs}
    return queries, corpus


def bm25_topk(queries, corpus, k=100):
    """Returns {qid: [docid,...]} top-k after removing BRIGHT's excluded_ids."""
    import bm25s, Stemmer
    stemmer = Stemmer.Stemmer("english")
    doc_ids = list(corpus.keys())
    retriever = bm25s.BM25()
    retriever.index(bm25s.tokenize([corpus[d] for d in doc_ids], stopwords="en", stemmer=stemmer))
    q_tok = bm25s.tokenize([q["query"] for q in queries], stopwords="en", stemmer=stemmer)
    max_ex = max((len(q["excluded"]) for q in queries), default=0)
    kk = min(k + max_ex, len(doc_ids))
    res, _ = retriever.retrieve(q_tok, k=kk, backend_selection="numpy")
    runs = {}
    for qi, q in enumerate(queries):
        ex = set(q["excluded"])
        runs[q["qid"]] = [doc_ids[j] for j in res[qi] if doc_ids[j] not in ex][:k]
    return runs


def load_trec_dl(year: str, max_queries: int = None, k: int = 100):
    """TREC Deep Learning passage ranking (2019 or 2020): graded qrels (0-3), first stage from the
    track's own official BM25 baseline run (scoreddocs on the base dataset) rather than indexing MS
    MARCO's 8.8M passages ourselves -- the "/judged" variant restricts to queries with qrels (43 for
    2019, 54 for 2020) but doesn't carry scoreddocs/docs_store itself, so those come from the base id.
    Returns (queries, corpus, runs) in the same shape load_bright + bm25_topk give, except "gold" is a
    {docid: grade} dict (graded relevance) instead of a list -- see metrics.ndcg_at_k."""
    import ir_datasets
    base_id = f"msmarco-passage/trec-dl-{year}"
    base = ir_datasets.load(base_id)
    judged = ir_datasets.load(f"{base_id}/judged")
    qtext = {q.query_id: q.text for q in judged.queries_iter()}
    qrels = {}
    for qr in judged.qrels_iter():
        qrels.setdefault(qr.query_id, {})[qr.doc_id] = qr.relevance
    runs_full = {}
    for sd in base.scoreddocs_iter():
        if sd.query_id in qtext:
            runs_full.setdefault(sd.query_id, []).append((sd.score, sd.doc_id))
    qids = sorted(qid for qid in qtext if qid in qrels and qid in runs_full)
    if max_queries:
        qids = qids[:max_queries]
    runs = {qid: [d for _, d in sorted(runs_full[qid], reverse=True)][:k] for qid in qids}
    doc_ids_needed = sorted({d for qid in qids for d in runs[qid]})
    store = base.docs_store()
    corpus = {doc.doc_id: doc.text for doc in store.get_many_iter(doc_ids_needed)}
    queries = [{"qid": qid, "query": qtext[qid], "gold": qrels[qid], "excluded": []} for qid in qids]
    return queries, corpus, runs


def save_json(obj, path):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f)
    os.replace(tmp, path)


def load_json(path, default=None):
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return default
