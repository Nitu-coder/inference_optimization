# Position-aware reasoning budget (simulated on the step-1 traces)

Script: `analysis/position_budget.py` → `position_budget.json`. 20 queries per domain, ReasonRank-7B, BM25 top-100,
window 20 / step 10 (9 windows; only the last, [0,20), writes the final top-10).

The replay reuses the saved interim rankings at 0 / 256 / 512 / … reasoning tokens. With full budget everywhere it
reproduces the real run exactly; this is asserted in the script. When lower windows are cut short, 7–10% of
window documents differ from what the saved traces saw, and those keep their incoming order. So this is an
approximation, to be confirmed with a real run of policy `topfull_low0` / `topfull_low256` (now in `rws/policies.py`).

| policy | reasoning tokens saved | ΔnDCG@10 vs full: biology / earth_sci / economics |
|---|---|---|
| 256 tokens everywhere | 56–59% | +0.000 / −0.004 / +0.006 |
| no thinking anywhere | 100% | −0.019 / −0.026 / −0.010 |
| **top window full, lower windows no thinking** | **88–90%** | **−0.006 / −0.004 / −0.001** |
| top window full, lower windows 256 | 50–51% | −0.004 / −0.003 / +0.003 |
| top window 256, lower windows no thinking | 95% | −0.006 / −0.009 / −0.004 |

All 95% CIs for the "top full" policies include 0 or sit within about 0.02 of it.

**Reading.** Reasoning adds about +0.01 to +0.026 nDCG@10 over no thinking. Almost all of that gain comes from the top
window. Thinking only there keeps about 70–90% of the gain at about 10% of the reasoning tokens. This also needs no peeks
and no extra model calls, so unlike the adaptive peek rule it should save real wall-clock time on any GPU. The lower
windows become plain short answers.
