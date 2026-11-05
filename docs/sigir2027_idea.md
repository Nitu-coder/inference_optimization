# SIGIR 2027 PoC: Idea Selection

**Target:** SIGIR 2027 full paper (San Jose, July 2027). According to aggregators, abstracts are due around **14 Jan 2027** and full papers around **21 Jan 2027** (AoE). Confirm both dates on sigir2027.org.
**Constraint:** a single consumer GPU (24 GB or less).
**Theme of this repo:** inference optimization.

> **Method note:** this survey was built from web search. The session could not open
> sigir2026.org or arxiv.org directly, so the 2026 picture comes from the ACM DL / researchr listings
> and an unofficial SIGIR'26 topic survey. Coverage of SIGIR 2022–2023 is thinner than coverage of 2024–2026.
> Before writing the paper, run a manual novelty check on arXiv (Oct 2026 onward) for the final idea.

---

## 1. What SIGIR has published on efficiency (2022–2026)

| Year | Efficiency thread at SIGIR | Representative work |
|---|---|---|
| 2022 | Cost of learned sparse retrieval | *An Efficiency Study for SPLADE Models* (short) |
| 2023 | Latency/FLOPs of sparse and late-interaction models | SPLADE/ColBERT pruning and compression line |
| 2024 | Dynamic pruning for learned sparse indexes | *Faster Learned Sparse Retrieval with Block-Max Pruning* (BMP) |
| 2025 | Pruning continued; LLM listwise reranking gets cheaper | *Superblock Pruning*; *Accelerating Listwise Reranking: Reproducing and Enhancing FIRST* (repro) |
| 2026 | Efficiency moves *inside* the LLM reranker | *Where Relevance Emerges* (middle-layer attention, 30–51% faster); *Learning to Route Queries to Heads*; *Layer-wise Token Compression for Efficient Document Reranking* (short); *Think When Needed: Model-Aware Reasoning Routing for LLM-based Ranking*; *Are LLM-Based Retrievers Worth Their Cost?*; *Beyond Relevance: … Reasoning Overhead in LLM-Based Retrieval* (repro); *K and Per-Term Thresholding*; LACONIC; *Semantic Recall for Vector Search* |

SIGIR'26 statistics: 234 of 1,271 full papers were accepted (18%). The largest themes were generative and sequential recommendation (about 62 papers), evaluation (about 53), and RAG (about 48). Only about 13 papers were tagged "efficiency", but efficiency also runs through the reranking, RAG, and agentic-search tracks.

**Trend:** the efficiency question has moved from *index and posting-list cost* (2022–2025) to *LLM compute per query* (2025–2026). The 2026 focus is on **reasoning rerankers** (Rank1, Rank-R1, Rank-K, REARANK, ReasonRank, ERank). These are strong on BRIGHT, but they are very slow: one report puts Rank-R1-14B at about 30 queries per hour.

---

## 2. Candidate directions: how open is each?

| # | Direction | Status (Nov 2026) | Fit for 1 GPU | Verdict |
|---|---|---|---|---|
| A | KV-cache / prefix reuse for LLM rerankers & RAG | **Crowded.** CacheBlend, KVLink (NeurIPS'25), HyperRAG, DoPR (Sep'26), RelaxKV, PCR, SIFT, LazyAttention | Good | Hard to be novel |
| B | Fast decoding for generative recommendation (semantic IDs) | **Crowded in 2026.** SID-MLP, STARK/UniSGR, STATIC, FlashTrie, RPG, "Separating Thinking from Spelling" | Medium | Race against industry labs |
| C | Learned sparse retrieval and dynamic pruning | **Mature.** BMP, Superblock, SAE-SPLADE, LACONIC, K/per-term thresholding | Good (CPU) | Incremental gains only |
| D | Internal-attention / layer-truncated reranking | **Hot at SIGIR'26** (3+ papers) | Good | Follow-ups likely in Jan '27, so it is risky |
| E | Passage-embedding compression for listwise rerank | PE-Rank, E2Rank | Good | Partially covered |
| F | **Efficient *reasoning* rerankers** | **Emerging, gaps remain.** "Stop Overthinking" (length-regularized distillation, *training-based*); TALRanker (tool-based selective compute); "Think When Needed" (route CoT on/off per query); Re3Rank (truncation to a *fixed* token budget) | **Very good**: 7B reasoning rerankers fit in 24 GB with vLLM | **Pick this one** |

### Gaps that remain open in F
1. **No training-free, adaptive early exit designed for rankings.** General LLM early-exit methods (DEER, answer convergence, EAT, REFRAIN, ASAG) assume a *scalar* answer, such as a math result. A reranker's answer is a **permutation**, and the IR metric (nDCG@10) only cares about the top of that permutation. Nobody has defined "convergence" in ranking terms (top-k stability, RBO, Kendall-τ on the head).
2. **Sliding-window listwise reranking spends the same reasoning on every window.** ReasonRank uses N=100, w=20, s=10, which means 9 windows each with a full reasoning chain. Windows near the bottom barely affect nDCG@10, yet they get the same thinking budget.
3. **Routing work is all-or-nothing.** "Think When Needed" and TALRanker decide *whether* to reason, not *how much*. Re3Rank's truncation uses a fixed budget. A *continuous, per-window, stop-when-stable* budget has not been explored.
4. The SIGIR'26 survey lists this as an open problem: *"combining RL-trained reasoning rerankers with cost-aware routing has no principled solution yet."*

---

## 3. Final idea

### **"Rank When Stable: Training-Free Anytime Early Exit for Reasoning Rerankers"**
(working title; an alternative is *"Stop Thinking When the Top-k Stops Moving"*)

**Core claim:** a reasoning reranker's *ranking* often stabilizes long before its *reasoning trace* ends. Detecting that point with cheap, ranking-native probes cuts reasoning tokens by about 40–70% with a loss of 0.5 nDCG@10 or less. The method needs no retraining and works with any off-the-shelf reasoning reranker.

### Method
1. **Checkpointed probing.** While the reranker generates `<think>…`, pause every *Δ* tokens, or at natural boundaries such as "\n\n", "Wait", or "Alternatively". At each pause, fork a probe: append `</think><answer>` and read the **interim ranking**.
   - *Cheap probe:* FIRST-style single forward pass, using first-identifier logits over the candidate IDs to get a full ranking in 1 token. Prefix caching makes it nearly free.
   - *Full probe:* greedily decode the permutation, about 60 tokens for w=20.
2. **Ranking-native stopping rule.** Stop when the interim rankings agree on the head for *m* consecutive probes. Agreement is measured with RBO@p or top-k set overlap (k=10), and it is combined with the probe's logit margin as a confidence signal. Then emit the final ranking.
3. **Position-aware window budgets.** In sliding-window reranking, give each window a budget based on how much its candidates can still affect nDCG@k. Bottom windows get small budgets or a no-think fallback. The top window keeps the full budget. Optionally, the stopping threshold can be tightened only for the final window.
4. **Optional fallback:** if the probe confidence stays low and the budget is spent, finish the full trace. This keeps the worst-case quality equal to the baseline's.

### Why it fits SIGIR (rather than ACL or NeurIPS)
- It is IR-specific: it uses permutation agreement, metric-aware (nDCG@k) budgeting, and sliding-window structure. These are not generic CoT tricks.
- It extends SIGIR'26 threads directly (Think When Needed, the reasoning-overhead repro, *Are LLM retrievers worth their cost*).
- It offers an analysis finding on its own: *when* in a reasoning trace does the ranking settle, and does that depend on query difficulty (BRIGHT vs DL19)?

### Research questions
- **RQ1:** How early does the head of the ranking stabilize in reasoning traces from Rank1, Rank-K, ReasonRank, and REARANK?
- **RQ2:** What efficiency–effectiveness Pareto front does ranking-stability early exit give, compared with fixed truncation (Re3Rank-style), no-think, and DEER-style confidence exit?
- **RQ3:** How much more do position-aware window budgets save, on top of RQ2?
- **RQ4:** Does the method generalize across reranker families (pointwise vs listwise) and domains (BRIGHT, BEIR, TREC DL)?

### Experimental setup (single 24 GB GPU)
- **Models:** ReasonRank-7B (main), Rank1-7B (pointwise), and REARANK-7B or Rank-K, all through vLLM in bf16 or AWQ-4bit, with prefix caching on.
- **Data:** TREC DL19/DL20 and BRIGHT (12 subsets), with BEIR (a few subsets) for generalization. First stage: BM25 (Pyserini) or ReasonIR top-100.
- **Baselines:** full reasoning; no-think; fixed-budget truncation (256/512/1024 tokens); DEER-style confidence exit; Think-When-Needed-style binary routing (approximated); FIRST (non-reasoning).
- **Metrics:** nDCG@10; reasoning tokens per query; wall-clock latency and QPS on the GPU; area under the token–nDCG curve.
- **Compute estimate:** BRIGHT has about 1.4k queries. With checkpointed probing at about 1–2k tokens per window, a full run on one 4090 takes roughly 1–3 GPU-days per model, which is feasible before January if the run starts in November.

### Timeline to the deadline (about 10 weeks)
| Weeks | Milestone |
|---|---|
| 1–2 | Reproduce ReasonRank-7B on DL19 and 2 BRIGHT subsets with vLLM; log full traces |
| 3 | **RQ1 offline analysis** on the logged traces, probing at checkpoints. Go/no-go: does the top-10 stabilize before 50% of the trace on at least 50% of windows? |
| 4–5 | Implement online early exit and position-aware budgets; tune on a dev split |
| 6–7 | Full runs: all models and datasets, plus baselines |
| 8 | Ablations: probe type, Δ, m, agreement metric, budget schedule |
| 9–10 | Writing and figures; submit the abstract around 14 Jan and the paper around 21 Jan |

### Risks and mitigations
- **The ranking doesn't stabilize early.** That result is still publishable as an analysis (or a short paper). The window-budget part (RQ3) does not depend on it.
- **A concurrent paper appears.** Start with the IR-specific parts (metric-aware window budgets, permutation agreement). Re3Rank's fixed truncation and DEER are the closest work, so state the differences clearly.
- **Probe overhead.** Use the 1-token FIRST probe with prefix caching. Report the overhead explicitly.

---

## 4. Novelty re-check (5 Nov 2026)

**Verdict: open for reranking specifically, but the general "early exit for reasoning models" area is crowded.** No paper found
does stop-when-the-ranking-is-stable for reasoning rerankers, or per-window reasoning budgets in sliding-window reranking.

**Closest work, and what still separates us from it**
| Work | What it does | Gap we fill |
|---|---|---|
| Think When Needed (SIGIR'26, 2601.18146) | Router picks Think or No-Think *before* generation | Binary choice made up front; we stop *during* reasoning, using the ranking itself |
| Stop Overthinking (2605.14450) | Self-distillation on shorter traces (~34–37% fewer tokens) | Needs training; ours is training-free and works with any model |
| Re3Rank (2611.02550) | Truncates the trace to a *fixed* budget (appendix) | Fixed budget, not adaptive per query or window |
| TALRanker (2607.10555) | Spends compute only on uncertain queries, via tools | Different mechanism; per query, not per window |
| Rerank Before You Reason (2601.14224) | Analysis of token cost across windows | Analysis only, no method |
| DEER, Dynasor-CoT, SABER, PUMA, EAT, FlashThink, Conformal Thinking | Generic early exit for math/QA (scalar answers) | None handles a *permutation* answer or nDCG@k-aware stopping |

**Threats reviewers will raise, and what we must do about them**
1. *"Reasoning doesn't help ranking anyway"* (Rethinking Reasoning in Document Ranking, ICLR'26). → Always report No-Think as a baseline. Show where reasoning helps (BRIGHT) and that our method keeps that gain while costing close to No-Think on easy queries.
2. *"Agreement between answers is an unsafe stop signal"* (Stable Answers, Unfinished Reasoning, 2609.09989). → Measure how often an early stop locks in a worse ranking than full reasoning would have produced, and add a confidence (logit-margin) check alongside agreement.
3. *"Token savings ≠ wall-clock savings"* (2605.17672). → Report real latency and QPS on the Kaggle GPU, including probe overhead.

**Contribution framing (must be IR-specific to be novel):** (a) stability measured on the ranking (top-k/RBO), not on a scalar answer; (b) per-window
budgets that depend on how much each window can still change nDCG@10; (c) the analysis finding of when rankings settle inside a reasoning trace.
