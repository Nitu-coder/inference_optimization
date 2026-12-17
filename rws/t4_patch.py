"""Make vLLM 0.10.x prefix caching work on T4 (sm_75, 64 KB shared memory per block).

vLLM's prefix-prefill Triton kernel (vllm/attention/ops/prefix_prefill.py, `_fwd_kernel` launch) hard-codes
BLOCK_M=128, BLOCK_N=64, num_unroll_cache=4, which needs 96 KB of shared memory: on T4 it fails with
"out of resource: shared memory, Required: 98304, Hardware limit: 65536". The kernel is generic in these tile
sizes, so smaller tiles (64/32, no unroll) fit in 64 KB. We patch the file on disk *before* vLLM is imported, so
vLLM's worker processes pick it up too."""
import importlib.util, os, re

_PAT = re.compile(r"BLOCK_M=128,(\s*)BLOCK_N=64,(\s*)num_unroll_cache=4,")
_NEW = r"BLOCK_M=64,\1BLOCK_N=32,\2num_unroll_cache=1,"
_MARK = "# rws-t4-patch"


def patch_prefix_prefill_for_t4():
    """Returns 'patched', 'already patched' or 'not found' (other vLLM versions). Does not import vLLM."""
    spec = importlib.util.find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        return "not found"
    path = os.path.join(list(spec.submodule_search_locations)[0], "attention", "ops", "prefix_prefill.py")
    if not os.path.exists(path):
        return "not found"
    src = open(path).read()
    if _MARK in src:
        return "already patched"
    new, n = _PAT.subn(_NEW, src)
    if n != 1:
        return "not found"
    with open(path, "w") as f:
        f.write(new + f"\n{_MARK}\n")
    return "patched"
