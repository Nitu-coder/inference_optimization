"""Judge prompts (plan Section 2.2).

Layout matters for cost: everything that is the same for all criteria of one
answer (system, question, reference, response) comes FIRST and the criterion
comes LAST, so the vLLM prefix cache reuses the answer prefix across
criteria, and across Tier 1 and Tier 2 (the only template difference between
Qwen3 thinking / non-thinking mode is inside the assistant turn).

TODO(before the real run): replace TIER2_SYSTEM / IMPLICIT_* with the exact
prompts from the RaR paper, Appendix A.6 (not reproduced here).
"""

TIER2_SYSTEM = (
    "You are a strict grader. Decide if the RESPONSE satisfies the CRITERION. "
    'Think briefly, then output JSON: {"satisfied": true|false}'
)

TIER1_SYSTEM = (
    "You are a strict grader. Decide if the RESPONSE satisfies the CRITERION. "
    "Answer with a single word: yes or no."
)

USER_TEMPLATE = (
    "QUESTION: {question}\n\n"
    "REFERENCE ANSWER: {reference}\n\n"
    "RESPONSE: {response}\n\n"
    "CRITERION: {criterion}"
)

TIER1_SUFFIX = "\n\nAnswer yes or no:"

# RaR-Implicit (S0'): one call, all criteria, one 1-10 score.
IMPLICIT_SYSTEM = (
    "You are a strict grader. Read the QUESTION, REFERENCE ANSWER, RESPONSE and the "
    "RUBRIC. Weigh how well the RESPONSE satisfies the rubric as a whole, then output "
    'JSON: {"score": <integer 1-10>}'
)
IMPLICIT_USER = (
    "QUESTION: {question}\n\nREFERENCE ANSWER: {reference}\n\nRESPONSE: {response}\n\n"
    "RUBRIC:\n{rubric}"
)


def criterion_text(c):
    """Pitfalls are judged positively ("the response avoids ...")."""
    if c["category"] == "Pitfall" and not c["text"].lower().startswith("avoid"):
        return f"The response avoids this mistake: {c['text']}"
    return c["text"]


def tier_messages(system, question, reference, response, criterion, suffix=""):
    return [
        {"role": "system", "content": system},
        {"role": "user", "content": USER_TEMPLATE.format(
            question=question, reference=reference, response=response,
            criterion=criterion) + suffix},
    ]
