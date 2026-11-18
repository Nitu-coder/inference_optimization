"""Rank When Stable: step-1 PoC (trace collection + offline stability analysis)."""
import os

# bm25s runs a JAX computation at import time if JAX is installed (Kaggle preinstalls it), and JAX then
# reserves 75% of GPU 0 (~11 GB on a T4), leaving no room for the reranker. BM25 does not need the GPU:
# keep JAX on the CPU and stop it from pre-reserving memory. Must be set before jax/bm25s is imported.
os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
