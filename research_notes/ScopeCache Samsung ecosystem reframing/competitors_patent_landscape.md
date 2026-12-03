# Competitor LLM Support Assistants, Managed Semantic Caching, and the LLM-Answer-Cache Patent Landscape (as of 2026-12-03)

Method note: research was done with web search only. Direct page fetches were blocked by this session's network allowlist for patents.google.com, patents.justia.com, patentlyze.com and kopp-online-marketing.com. So patent facts below come from search-result snippets of those pages (Google Patents, Justia, USPTO Official Gazette, ipauthor), not from reading the full claims. Every patent item needs a claims check on Google Patents before it is relied on. Items marked **[UNVERIFIED]** could not be confirmed against a primary record.

## Q1. Which competitors run (or are moving to) LLM/AI support assistants over device documentation, and what do they disclose?

### Takeaway
By late 2026, Apple, Google, Microsoft and Huawei all ship or test LLM assistants that answer "how do I / why is my device doing X" questions. Apple uses an LLM support chatbot plus an AI phone agent. Google has Gemini "Device Help" on Pixel. Microsoft has the on-device "Mu" Settings agent. Huawei has Xiaoyi as a system-level agent. None of them publicly discloses its RAG or caching design. I found no reliable sources for Xiaomi, OPPO/OnePlus or LG.

### Cited Findings
**Apple**
- Apple began testing an AI "Support Assistant" in the Apple Support app in Aug 2025. It answers questions about device features, suggests fixes, walks users through troubleshooting and can escalate to a live advisor — [MacRumors, 2025-08-05](https://www.macrumors.com/2025/08/05/apple-support-assistant-early-preview/); [9to5Mac, 2025-08-05](https://9to5mac.com/2025/08/05/apple-rolls-out-limited-ai-chatbot-test-in-its-support-app/)
- Apple was still adding features to the Support Assistant in Feb 2026 — [MacRumors, 2026-02-03](https://www.macrumors.com/2026/02/03/apple-support-assistant-update/)
- Scope is limited: it will not answer questions about unreleased products or topics outside Apple's ecosystem. Apple's Support Assistant Terms of Use (effective March 2026, per search snippet) warn that the generative models "may occasionally inadvertently generate incorrect, misleading, incomplete, offensive, or harmful outputs" — [Apple Support Assistant Terms of Use](https://www.apple.com/legal/sales-support/support-assistant/)
- An AI voice assistant now answers 1-800-APL-CARE in the US and Canada. The in-app chatbot is being tested in a new "Ask" tab with limited users. A tipster's claim that Sierra AI is the vendor is unconfirmed — [MacRumors, 2026-08-26](https://macrumors.com/2026/08/26/1-800-apl-care-ai-assistant/)
- Earlier reporting called it a "ChatGPT-style" support assistant under development — [MacRumors, 2025-07-08](https://www.macrumors.com/2025/07/08/apple-support-assistant/)
- Apple has not said which model (in-house or partner) powers it. I found no disclosure on RAG, caching or scale — [MacRumors, 2025-08-05](https://www.macrumors.com/2025/08/05/apple-support-app-assistant/)

**Google**
- Gemini "Device Help" (a Labs feature in the Gemini app) lets users describe a Pixel problem in plain language. It inspects active settings and device data, diagnoses issues and can change settings such as brightness, battery saver, DND, sounds and network — [9to5Google, 2026-08-24](https://9to5google.com/2026/08/24/pixel-11-pro-gemini-device-help/); [Android Authority](https://www.androidauthority.com/google-gemini-device-help-on-pixel-3695104/); [heise, 2026](https://www.heise.de/en/news/Pixel-11-Pro-first-Gemini-helps-with-device-control-11437312.html)
- Availability reports conflict. It launched first on the Pixel 11 Pro, and a later report says it rolled out to all Pixels on Android 17 back to the Pixel 6. It is reported as English-only, Android 17+, primary profile only. It will not change location or security settings, factory reset, PIN or app permissions — [gagadget](https://gagadget.com/en/724239-gemini-device-help-rolls-out-to-all-pixel-phones-on-android-17/); [MakeUseOf](https://www.makeuseof.com/google-gemini-device-help-pixel/)
- One outlet notes the feature is "still catching up on accuracy" — [MakeUseOf](https://www.makeuseof.com/google-gemini-device-help-pixel/)
- Google also has a Pixel Help article for Proactive Assistance on Pixel — [Pixel Phone Help](https://support.google.com/pixelphone/answer/17579905?hl=en)

**Microsoft**
- The Windows 11 "agent in Settings" runs on Mu, a small on-device language model (third parties report about 330M parameters). Mu is fully offloaded to the NPU at more than 100 tokens/s and maps natural-language requests to Settings function calls without an internet connection. It was fine-tuned on more than 3.6M examples covering hundreds of settings, builds on Phi Silica, and is available on Copilot+ PCs (Insiders first) — [Windows Experience Blog, 2025-06-23](https://blogs.windows.com/windowsexperience/2025/06/23/introducing-mu-language-model-and-how-it-enabled-the-agent-in-windows-settings); [InfoQ, 2025-06](https://www.infoq.com/news/2025/06/microsoft-mu/); [Windows Central](https://www.windowscentral.com/software-apps/windows-11/heres-the-secret-behind-microsofts-ai-agents-meet-mu-the-compact-ai-model-transforming-settings-on-your-pc)
- A review notes that not every query finds the right setting — [PhoneArena](https://www.phonearena.com/news/microsoft-is-quietly-giving-your-laptop-settings-a-brain-and-its-not-copilot_id172238)

**Huawei**
- HarmonyOS 6 (HDC 2025) introduced an Intelligent Agent Framework, with Xiaoyi (Celia) as the single entry point to AI services on phones, tablets and PCs — [GSMArena, 2025](https://m.gsmarena.com/huawei_unveils_harmonyos_6_with_new_ai_framework_dev_beta_now_out-news-68349.php); [TMTPost, 2025-10-27](https://www.tmtpost.com/7738826.html); [SCMP](https://scmp.com/tech/big-tech/article/3315287/huawei-opens-harmonyos-6-developers-unveils-ai-agents-and-cloud-architecture-updates)
- At HDC 2026 (June 2026), HarmonyOS 7 makes Xiaoyi a system-level agent that routes intents to system capabilities without opening apps. Reports cite 2,100+ exposed system capabilities. The LLM was not disclosed (aggregator source; verify) — [ifanr, 2026](https://www.ifanr.com/1668931); [DEV Community (aggregator)](https://dev.to/gentic_news/huawei-harmonyos-7-ships-2100-system-level-ai-agent-capabilities-450k); [SCMP](https://www.scmp.com/tech/article/3356952/huawei-arms-harmonyos-2000-ai-agents-challenge-apple)

**Amazon**
- Alexa+ costs $19.99/month standalone or is free with Prime, rolling out in phases through 2026 (third-party guide) — [Technobezz, 2026](https://www.technobezz.com/echo-dot-max-not-responding-fix)
- User reports (May 2026) say Alexa+ cannot process the Sonos skill — [Sonos Community](https://en.community.sonos.com/amazon-alexa-sonos-229102/alexa-wont-play-any-music-6933809)

### Inferences
- Every major platform vendor except those I could not verify now answers device-help questions with an LLM. Apple and Google do this at consumer scale (support app, phone line, Gemini app). That makes reusing cached answers safely (right model, OS version, region, current doc version) a problem competitors face directly. The Gemini Device Help design, which reads live device state, implies answers depend on device context. That is the same condition that makes naive semantic caching unsafe.
- Microsoft's on-device Mu agent and Apple's cloud assistant are two ends of the on-device/cloud spectrum. A hybrid answer cache fits between them.

### Gaps
- No public disclosure from Apple, Google, Microsoft or Huawei of RAG pipelines, caching, query volumes or cache hit rates for these assistants.
- Xiaomi (HyperOS / HyperAI / Xiao Ai), OPPO/OnePlus and LG: searches returned nothing reliable on AI assistants over product manuals or help docs.
- Amazon: no source found that specifically describes Alexa+ answering Echo device-help questions from documentation.

## Q2. Managed semantic-caching products from cloud vendors: published features (TTL, metadata filters, invalidation)

### Takeaway
Semantic caching for LLM responses is a commodity managed feature (Azure APIM + Managed Redis, Redis LangCache, AWS ElastiCache/Valkey, open-source GPTCache). These products offer a similarity threshold, TTL and simple metadata or attribute filtering and deletion. None of the documentation I found describes automatic invalidation tied to source-document revisions or reuse of part of a cached answer.

### Cited Findings
- **Azure API Management**: `llm-semantic-cache-lookup` and `llm-semantic-cache-store` policies. They need an Embeddings deployment and Azure Managed Redis with RediSearch (which can only be enabled when the cache is created). `score-threshold` controls match strictness and the store policy takes a `duration`. Public preview was announced in 2024 — [Microsoft Learn: Enable semantic caching](https://learn.microsoft.com/azure/api-management/azure-openai-enable-semantic-caching); [Microsoft Learn: store policy](https://learn.microsoft.com/th-th/Azure/api-management/llm-semantic-cache-store-policy); [Azure update](https://azure.microsoft.com/es-es/updates/public-preview-azure-openai-semantic-caching-policy-in-azure-api-management/)
- The APIM caching overview lists "semantic caching support" and "data preloading and purging" for external caches, and calls cache availability "best effort" — [Microsoft Learn: caching overview](https://learn.microsoft.com/azure/api-management/caching-overview)
- Microsoft also documents semantic cache patterns on Cosmos DB and Azure Managed Redis (May 2025) — [Microsoft Learn: Cosmos DB semantic cache](https://learn.microsoft.com/en-us/azure/cosmos-db/gen-ai/semantic-cache); [Azure dev blog, 2025-05-13](https://devblogs.microsoft.com/all-things-azure/accelerate-ai-applications-with-semantic-caching-on-azure-managed-redis/)
- **Redis LangCache** (managed service): entries carry key/value "attributes". A search with attributes returns only entries that match them. `DELETE /v1/caches/{cacheId}/entries` deletes entries that contain all the given attributes, and with no attributes it deletes everything. RedisVL `LangCacheSemanticCache` supports `attributes` on check and `delete_by_attributes`, with default `ttl` in seconds. RedisVL filter expressions are not supported in LangCache — [Redis docs: LangCache API & SDK](https://redis.io/docs/latest/develop/ai/langcache/api-examples); [Redis docs: LangCache as RedisVL backend](https://redis.io/docs/latest/develop/ai/redisvl/user_guide/how_to_guides/langcache_semantic_cache/)
- **AWS**: AWS published a database blog on optimizing LLM response cost and latency with caching — [AWS Database Blog](https://aws.amazon.com/cn/blogs/database/optimize-llm-response-costs-and-latency-with-effective-caching/). A third-party write-up describes ElastiCache for Valkey vector search as AWS's most explicitly documented semantic-cache path, with similarity thresholds, tag/numeric metadata filters, per-key TTL and real-time index updates (secondary source) — [hidekazu-konishi.com](https://hidekazu-konishi.com/entry/semantic_caching_for_llm_applications_on_aws.html)
- **GPTCache (Zilliz, open source)**: in-app library with FAISS/Qdrant/Redis/Milvus/Weaviate backends and configurable LRU eviction, TTL and similarity threshold (secondary source) — [Spheron blog, 2026](https://www.spheron.network/blog/semantic-cache-llm-inference-gpu-cloud/)
- CDN/edge vendors also market semantic caching (e.g., Fastly) — [Fastly: What is semantic caching](https://www.fastly.com/learning/what-is-semantic-caching)

### Inferences
- The baseline commercial feature set is embedding similarity, threshold, TTL and flat attribute filters, plus a bulk delete by attribute. Invalidating on document version changes, or reusing cached answers conditioned on scope, has to be built by hand (for example, tagging entries with a doc ID and calling delete-by-attributes on update). That gap between "available" and "productized" is useful framing.

### Gaps
- Google Vertex AI: no official semantic response-cache documentation found. Vertex "context caching" is prompt/KV caching, not answer caching (not verified in this session).
- AWS official ElastiCache semantic-cache docs and any Bedrock-native response cache were not confirmed from primary docs.
- No vendor documentation found for invalidation driven by document change, or for partial-answer reuse.

## Q3. Patents and published applications on LLM response caching, partial reuse, context-conditioned reuse, invalidation on document update, hybrid on-device/cloud caching

### Takeaway
Patent filings on LLM answer caching exist and are growing: Inventus US 12,259,913 B1 (granted 2025), Microsoft US20260017456A1 (semantic caching with CDN for RAG, currently facing a §101 rejection), and a reported Samsung 2026 application on tiered cached-answer lookup for an AI assistant (number unverified). I found no patent that clearly claims (i) reusing part of a cached answer, (ii) invalidating cached LLM answers when source documents change, or (iii) a hybrid on-device/cloud LLM answer cache. Search coverage was limited, so this is not a clearance opinion.

### Cited Findings (patents and applications)
| Publication | Assignee | Dates | One-line summary | Source |
|---|---|---|---|---|
| **US 12,259,913 B1** "Caching large language model (LLM) responses using hybrid retrieval and reciprocal rank fusion" | Inventus Holdings, LLC (Juno Beach, FL). Inventors B. H. Muschett, J. G. Odom | Issued 2025-03-25 | Cache preloaded offline with Q&A pairs. Semantic and lexical retrieval over cached answers fused by reciprocal rank fusion to pick the cached answer | [USPTO Official Gazette](https://patentsgazette.uspto.gov/week12/OG/html/1532-4/US12259913-20250325.html); [Google Patents](https://patents.google.com/patent/US12259913); [USPTO PDF](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12259913) |
| **US20260017456A1** "Advanced semantic caching with CDN for RAG-based LLM applications" (App. No. 18/772,080) | Microsoft Technology Licensing, LLC | Filed 2024-07-12. Published 2026-01-15 (from a Google Patents citation table). Non-final §101 office action reported (page updated 2026-04-19) | Semantic cache of RAG/LLM answers at the CDN. Per the examiner summary, it involves associating requests with user-specific authorization and conditionally delivering cached content based on access permission | [ipauthor Prosecution Insights](https://insights.ipauthor.com/18772080.html); number/date seen in the citing-family table reached via [Google Patents search result](https://patents.google.com/patent/US20250321968A1/en). The link between the publication number and the application number is **[UNVERIFIED]** |
| **Samsung application: "AI assistant with smarter query caching"** | Samsung (per secondary source) | Filed 2026-01-28, published 2026-06-25 (per secondary source. A 5-month gap suggests an earlier priority date or a different record) | Tiered lookup before calling the full model: keyword match, then a log of past processed queries and answers, then the full LLM | [patentlyze write-up](https://patentlyze.com/patent/ai-assistant-smarter-query-caching/). **[UNVERIFIED: publication number, assignee entity, dates]** |
| **US20250321968A1** "Deep search using large language models" | Microsoft (per search snippet; not confirmed) | Published 2025 | Deep-search system whose query response includes prior cached results when available | [Google Patents](https://patents.google.com/patent/US20250321968A1/en) |
| **US20250165752A1** "Systems and methods for processing data for large language models" | Assignee not shown in snippet **[UNVERIFIED]** | Published 2025 | Caches LLM provider responses and reuses them for later requests that pass a similarity threshold. Routes across cloud LLM providers | [Google Patents](https://patents.google.com/patent/US20250165752A1/en) |
| **US20250291722A1** "Caching policy to cache key-value vectors" | Assignee not confirmed **[UNVERIFIED]** | Published 2025 | KV-cache reuse for prompt prefixes. States it can be combined with semantic cache approaches. Adjacent, not answer caching | [Google Patents](https://patents.google.com/patent/US20250291722A1/en) |
| **US 12,367,191** "Systems and methods for searching database structures using semantically and categorically similar queries" | Assignee not shown **[UNVERIFIED]** | Issued 2025-07-22 | Compares the user query and generated similar queries against queries stored in a cache database | [Justia](https://patents.justia.com/patent/12367191) |
| **US 12,517,941** "Retrieval-augmented generation for large language models" | POMA AI GmbH | Issued 2026-01-06 | Detects updates to an input document, diffs it, and has the LLM regenerate only the affected outline sections. Closest found to "update-driven" handling, but it targets document outlines, not cached answers | [Justia](https://patents.justia.com/patent/12517941) |
| **US 12,387,050** "Multi-stage LLM with unlimited context" | Assignee not shown **[UNVERIFIED]** | Issued 2025-08-12 | Router sends prompts either to the LLM or to a "thought cache" of previously generated intermediate thoughts (caches reasoning, not final answers) | [Justia](https://patents.justia.com/patent/12387050) |
| **CN121745114A** | Assignee not shown **[UNVERIFIED]** | 2026 (CN) | Front-end dialogue-state cache for a lightweight LLM. A semantic primary key derived from question semantics lets same-meaning queries hit the cache | [PatSnap Eureka](https://eureka.patsnap.com/patent/CN121745114A) |
| USPTO 12639348 / 12724801 "Method and system for optimizing use of RAG pipelines in generative AI applications" | Not shown **[UNVERIFIED]** | 2026 | RAG pipeline optimization. Snippets showed only priority claims, so relevance to caching is unknown | [USPTO PDF 12639348](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12639348); [USPTO PDF 12724801](https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/12724801) |
| **US6347314B1** "Answering queries using query signatures and signatures of cached semantic regions" (pre-LLM) | Not confirmed | ~2002 | Database semantic caching: partial answer from cached region plus a computed "remainder query". Old prior art for partial reuse of cached results | [Google Patents](https://patents.google.com/patent/US6347314B1/en) |
| Microsoft semantic cache with per-entry distance thresholds | Microsoft (per a third-party summary) | Not given | Generates synthetic paraphrases of cached questions to learn a unique distance threshold per cache entry | [Kopp Online Marketing summary](https://www.kopp-online-marketing.com/patents-papers/system-and-method-for-processing-queries-against-semantic-cache-entries-using-unique-distance-based-thresholds). **[UNVERIFIED: number, date]** |

- Examiner's view on the Microsoft application (18/772,080): the CDN and RAG elements are generic environments for an abstract idea, with no specific improvement to CDN, cache architecture, access control or LLM technology. The cited art includes a semantic-caching-for-QA reference and a CDN reference covering per-user authorization and conditional delivery of cached content — [ipauthor](https://insights.ipauthor.com/18772080.html)

### Cited Findings (non-patent prior art relevant to novelty, 2024–2026)
- ContextCache, context-aware semantic cache for multi-turn queries. Reports +10.9% precision and +14.8% recall vs GPTCache — [arXiv 2506.22791](https://arxiv.org/abs/2506.22791)
- MeanCache, user-centric / privacy-aware semantic cache (2024) — [arXiv 2403.02694](https://arxiv.org/pdf/2403.02694)
- GPT Semantic Cache, Redis-backed. Reports 61.6–68.8% hit rates — [arXiv 2411.05276](https://arxiv.org/html/2411.05276v3)
- Semantic caching of contextual summaries for QA — [arXiv 2505.11271](https://arxiv.org/pdf/2505.11271)
- IC-Cache, in-context caching for LLM serving — [arXiv 2501.12689](https://arxiv.org/pdf/2501.12689)
- Generative caching system that synthesizes answers from multiple cached responses — [arXiv 2503.17603](https://arxiv.org/html/2503.17603v1); TweakLLM, which routes cached responses through a small LLM to tailor them — [arXiv 2507.23674](https://arxiv.org/pdf/2507.23674). Both are relevant to "reusing parts of cached answers"
- Generative caching for structurally similar prompts — [arXiv 2511.17565](https://arxiv.org/pdf/2511.17565)
- MVR-cache, prompt segmentation plus multi-vector retrieval for semantic caching — [arXiv 2605.24914](https://arxiv.org/html/2605.24914)
- SemanticALLI, which caches intermediate reasoning representations — [arXiv 2601.16286](https://arxiv.org/pdf/2601.16286)
- CacheSense, freshness-aware semantic caching with selective invalidation when RAG knowledge-base documents change — [ResearchGate](https://www.researchgate.net/publication/404941448_CacheSense_Freshness-Aware_Semantic_Caching_with_Selective_Invalidation_for_LLM-Serving_Backends)
- PerCache, predictive hierarchical cache for RAG on mobile devices (on-device prior art) — [arXiv 2601.11553](https://arxiv.org/pdf/2601.11553)
- Safety-conditioned cache routing for LLM response reuse — [arXiv 2611.10418](https://arxiv.org/pdf/2611.10418); "Similarity Is Not Validity", which defends semantic caches against poisoning and falls back to the LLM on a rejected hit — [arXiv 2609.35908](https://arxiv.org/pdf/2609.35908); LaCache, robust semantic caching — [arXiv 2608.01718](https://arxiv.org/pdf/2608.01718)
- Multi-turn semantic caching — [arXiv 2611.01077](https://arxiv.org/pdf/2611.01077)
- Practitioner guidance on source-aware invalidation (mark answers citing an old document revision as stale) — [DEV Community](https://dev.to/jackm-singularity/source-aware-llm-cache-invalidation-build-a-freshness-contract-43d7); [Respan, 2026](https://www.respan.ai/articles/cache-invalidation-llm-apps)
- A practitioner reports that sub-query (atomic-intent) decomposition caching cost more than it saved — [DEV Community](https://dev.to/vinay_budideti/i-built-a-semantic-cache-that-cuts-llm-api-costs-by-72-what-actually-worked-and-what-didnt-19ia)

### Inferences
- The field is crowded at the level of "embed the query, find a similar cached answer, apply a threshold". Patentable novelty is more likely in the conditions placed on reuse (scope, device or context validity), invalidation tied to document revisions, and safe partial reuse. The academic art (CacheSense on invalidation, ContextCache on context, generative caching and TweakLLM on partial or recomposed reuse, PerCache on mobile) is the main novelty risk, more than patents.
- Microsoft's §101 rejection suggests that claims reciting only a generic cache plus LLM plus a delivery environment are vulnerable. Claims should recite a concrete technical mechanism.
- The reported Samsung 2026 filing (tiered keyword, then past-query log, then LLM) shows Samsung already filing in this area. It should be pulled and checked for overlap and for self-citation.

### Gaps
- Could not fetch Google Patents or Justia (blocked by the network allowlist), so claims, assignees and legal status of most items above are unverified. patents.google.com, patents.justia.com and patentlyze.com would need to be allowed in the session's network settings for verification.
- No Apple, Google LLC, Huawei or Amazon patent specifically on LLM *answer* caching was found in search results. This may be an indexing gap, not proof of absence.
- No patent found that claims hybrid on-device/cloud LLM answer caching, or invalidation of cached LLM answers on document update. Both need a dedicated Google Patents / USPTO PPUBS search with CPC G06F16/2455, G06F16/24552 (query caching), G06F40/, G06N3/0475 and assignee filters.

## Q4. Public incidents of support chatbots giving wrong, outdated or invented answers

### Takeaway
Courts and the market have shown that companies own what their support bots say. Air Canada was held liable in 2024, and the Cursor bot's invented policy in 2025 caused cancellations. Vendors themselves (Apple's terms, reviews of Gemini Device Help and the Mu agent) admit the outputs can be wrong. I found no public incident specifically about a wrong device model or wrong region.

### Cited Findings
- **Air Canada (Feb 2024)**: a British Columbia Civil Resolution Tribunal (2024 BCCRT 149) held Air Canada liable for its chatbot's invented bereavement-fare policy. It rejected the argument that the chatbot was a separate legal entity and awarded about CA$812 — [CBS News](https://www.cbsnews.com/news/aircanada-chatbot-discount-customer); [Above the Law, 2024-02](https://abovethelaw.com/2024/02/airline-said-its-not-responsible-for-terrible-advice-from-its-own-customer-service-ai-bot-the-court-disagreed)
- **Cursor / Anysphere (Apr 2025)**: AI support agent "Sam" told users of a nonexistent one-device-per-subscription policy. This caused a backlash and cancellations, and the co-founder publicly corrected it — [The Register, 2025-04-18](https://www.theregister.com/2025/04/18/cursor_ai_support_bot_lies/); [Fortune](https://fortune.com/article/customer-support-ai-cursor-went-rogue/); [CX Network](https://www.cxnetwork.com/artificial-intelligence/news/chatbot-hallucination-backlash)
- Commentary that courts hold companies liable for what their chatbots say — [PYMNTS](https://www.pymnts.com/?p=3911029)
- Apple's Support Assistant terms explicitly warn of incorrect, misleading or incomplete outputs — [Apple](https://www.apple.com/legal/sales-support/support-assistant/)
- Gemini Device Help is "still catching up on accuracy" — [MakeUseOf](https://www.makeuseof.com/google-gemini-device-help-pixel/). Microsoft's Settings agent does not always find the right setting — [PhoneArena](https://www.phonearena.com/news/microsoft-is-quietly-giving-your-laptop-settings-a-brain-and-its-not-copilot_id172238)
- Research shows semantic caches can serve wrong answers when similarity is high but validity is not, including through poisoning — [arXiv 2609.35908](https://arxiv.org/pdf/2609.35908)

### Inferences
- The liability precedent (Air Canada) and the reputational precedent (Cursor) make a stale or out-of-scope cached answer a business risk, not just a quality metric. A wrong-model or wrong-region answer served from cache is the same failure mode with less visibility. In that case the error is replayed to many users instead of hallucinated once.

### Gaps
- No documented public incident found where a device maker's support bot gave a wrong-model, wrong-region or outdated-firmware answer, or where a cached LLM answer was the root cause.
