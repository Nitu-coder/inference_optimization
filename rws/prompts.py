"""Prompt construction and answer parsing, copied from ReasonRank (PromptMode.RANK_GPT_reasoning)
so that our runs match the published model's training format exactly.
Source: github.com/8421BCD/ReasonRank (listwise_prompt_r1.toml, utils.py, rerank/rank_listwise_os_llm.py)."""
import re

SYSTEM_PROMPT_REASONING = (
    "You are RankLLM, an intelligent assistant that can rank passages based on their relevance to the query. "
    "Given a query and a passage list, you first thinks about the reasoning process in the mind and then provides "
    "the answer (i.e., the reranked passage list). The reasoning process and answer are enclosed within <think> "
    "</think> and <answer> </answer> tags, respectively, i.e., <think> reasoning process here </think> "
    "<answer> answer here </answer>."
)
ANSWER_PATTERN = r"<think>.*?</think>\s*<answer>(.*?)</answer>"

# Appended to a partial reasoning trace to force the model to answer now ("peek").
PROBE_SUFFIX = "\n</think>\n<answer>"


def replace_number(s: str) -> str:
    return re.sub(r"\[(\d+)\]", r"(\1)", s)


def doc_to_content(tokenizer, text: str, max_length: int) -> str:
    content = text.strip()
    content = tokenizer.convert_tokens_to_string(tokenizer.tokenize(content)[:max_length])
    return replace_number(content)


def build_prompt(tokenizer, query: str, passages: list, max_length: int = 512) -> str:
    """passages: list of passage texts in window order. Returns chat-templated prompt string."""
    query = replace_number(query).strip()
    num = len(passages)
    ctx = (f"I will provide you with {num} passages, each indicated by a numerical identifier []. "
           f"Rank the passages based on their relevance to the search query: {query}.\n\n")
    for i, p in enumerate(passages, 1):
        ctx += f"[{i}] {doc_to_content(tokenizer, p, max_length)}\n"
    ctx += (f"Search Query: {query}.\nRank the {num} passages above based on their relevance to the search query. "
            f"All the passages should be included and listed using identifiers, in descending order of relevance. "
            f"The format of the answer should be [] > [], e.g., [2] > [1].")
    messages = [{"role": "system", "content": SYSTEM_PROMPT_REASONING},
                {"role": "user", "content": ctx}]
    return tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def parse_permutation(text: str, n: int, answer_only: bool = False) -> list:
    """Return a full permutation of range(n) (0-based) from model output.
    Mirrors ReasonRank's _clean_response/_remove_duplicate/receive_permutation:
    take the <answer> span, keep digits, dedupe, drop out-of-range ids, then append
    missing ids in original order. answer_only=True means `text` is already the answer span."""
    if not answer_only:
        m = re.search(ANSWER_PATTERN, text.lower(), re.DOTALL)
        if m:
            text = m.group(1)
        elif "<answer>" in text:
            text = text.split("<answer>")[-1]
        else:
            text = ""  # reasoning ran out of budget: no answer -> keep original order
    text = text.split("</answer>")[0]
    ids = [int(x) - 1 for x in re.findall(r"\d+", text)]
    out = []
    for i in ids:
        if 0 <= i < n and i not in out:
            out.append(i)
    out += [i for i in range(n) if i not in out]
    return out


def answer_found(text: str) -> bool:
    return "<answer>" in text
