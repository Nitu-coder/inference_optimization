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
