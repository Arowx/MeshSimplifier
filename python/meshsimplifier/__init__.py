"""MeshSimplifier: game-oriented triangle mesh simplification.

reference.Simplifier   pure Python/numpy reference implementation (always available)
native.NativeSimplifier / native.simplify_parallel   the C library via ctypes (needs a build)
"""
from .reference import Simplifier, cluster_simplify

try:
    from .native import NativeSimplifier, simplify_parallel
except OSError:  # C library not built yet
    NativeSimplifier = simplify_parallel = None

__all__ = ["Simplifier", "cluster_simplify", "NativeSimplifier", "simplify_parallel"]
__version__ = "0.2.0"
