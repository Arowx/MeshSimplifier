"""ctypes binding for the C library (libmeshsimplifier.so / meshsimplifier.dll / libmeshsimplifier.dylib)."""
import ctypes
import os
import numpy as np

_here = os.path.dirname(os.path.abspath(__file__))
_root = os.path.abspath(os.path.join(_here, "..", ".."))
_names = ["meshsimplifier.dll", "libmeshsimplifier.dll", "libmeshsimplifier.so", "libmeshsimplifier.dylib"]
_dirs = [_here, os.path.join(_root, "build"), os.path.join(_root, "build", "Release"),
         os.path.join(_root, "build", "Debug")]
_cands = [os.environ.get("MESHSIMPLIFIER_LIB", "")] + [os.path.join(d, n) for d in _dirs for n in _names]
_lib = None
for p in _cands:
    if p and os.path.exists(p):
        _lib = ctypes.CDLL(os.path.abspath(p))
        break
if _lib is None:
    raise OSError("meshsimplifier shared library not found: build it (cmake or make) or set MESHSIMPLIFIER_LIB")

QUADRIC = {"plane": 0, "prob": 1}
SEAMS = {"ignore": 0, "protect": 1, "soft": 2}
PLACE = {"endpoint": 0, "optimal": 1}
STRATEGY = {"greedy": 0, "batched": 1}


class Options(ctypes.Structure):
    _fields_ = [("quadric", ctypes.c_int), ("seams", ctypes.c_int), ("placement", ctypes.c_int),
                ("line_w", ctypes.c_float), ("border_w", ctypes.c_float), ("seam_w", ctypes.c_float),
                ("flip_dot", ctypes.c_float), ("sigma_p_rel", ctypes.c_float), ("sigma_n", ctypes.c_float),
                ("weld_rel", ctypes.c_float), ("attr_w", ctypes.c_float), ("attr_seam_dims", ctypes.c_int),
                ("strategy", ctypes.c_int), ("batch_frac", ctypes.c_float)]


_F = ctypes.POINTER(ctypes.c_float)
_U = ctypes.POINTER(ctypes.c_uint32)
_lib.ms_default_options.argtypes = [ctypes.POINTER(Options)]
_lib.ms_create.restype = ctypes.c_void_p
_lib.ms_create.argtypes = [_F, ctypes.c_size_t, _F, ctypes.c_size_t, _U, ctypes.c_size_t, ctypes.POINTER(Options)]
_lib.ms_run.restype = ctypes.c_size_t
_lib.ms_run.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_double]
_lib.ms_set_mode.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_int]
_lib.ms_index_count.restype = ctypes.c_size_t
_lib.ms_index_count.argtypes = [ctypes.c_void_p]
_lib.ms_get_indices.restype = ctypes.c_size_t
_lib.ms_get_indices.argtypes = [ctypes.c_void_p, _U]
_lib.ms_get_vertices.argtypes = [ctypes.c_void_p, _F, _F]
_lib.ms_last_error.restype = ctypes.c_double
_lib.ms_last_error.argtypes = [ctypes.c_void_p]
_lib.ms_destroy.argtypes = [ctypes.c_void_p]
_lib.ms_simplify_parallel.restype = ctypes.c_size_t
_lib.ms_simplify_parallel.argtypes = [_F, ctypes.c_size_t, _F, ctypes.c_size_t, _U, ctypes.c_size_t, ctypes.c_size_t,
                                      ctypes.POINTER(Options), ctypes.c_int, _U, _F, _F]


def simplify_parallel(V, F, attrs, target_tris, threads=0, **kw):
    """Multithreaded one-shot simplification. Returns dict(V, A, F, src_index) like export()."""
    V = np.ascontiguousarray(V, np.float32)
    I = np.ascontiguousarray(np.asarray(F).ravel(), np.uint32)
    A = None if attrs is None else np.ascontiguousarray(attrs, np.float32)
    o = options(**kw)
    out = np.zeros_like(I)
    Vo = np.zeros_like(V)
    Ao = None if A is None else np.zeros_like(A)
    n = _lib.ms_simplify_parallel(V.ctypes.data_as(_F), len(V), None if A is None else A.ctypes.data_as(_F),
                                  0 if A is None else A.shape[1], I.ctypes.data_as(_U), len(I), int(target_tris) * 3,
                                  ctypes.byref(o), int(threads), out.ctypes.data_as(_U), Vo.ctypes.data_as(_F),
                                  None if Ao is None else Ao.ctypes.data_as(_F))
    Fo = out[:n].reshape(-1, 3).astype(np.int64)
    used, inv = np.unique(Fo.ravel(), return_inverse=True)
    return {"V": Vo[used].astype(float), "A": None if Ao is None else Ao[used].astype(float),
            "F": inv.reshape(-1, 3), "src_index": used}


def options(quadric="plane", seams="soft", placement="endpoint", strategy="batched", **kw):
    o = Options()
    _lib.ms_default_options(ctypes.byref(o))
    o.quadric, o.seams, o.placement = QUADRIC[quadric], SEAMS[seams], PLACE[placement]
    o.strategy = STRATEGY[strategy]
    for k, v in kw.items():
        setattr(o, k, v)
    return o


class NativeSimplifier:
    """C implementation; same shape as reference.Simplifier.run(): snapshots with V, A, F."""

    def __init__(self, V, F, attrs=None, **kw):
        self.V = np.ascontiguousarray(V, np.float32)
        self.I = np.ascontiguousarray(np.asarray(F).ravel(), np.uint32)
        self.A = None if attrs is None else np.ascontiguousarray(attrs, np.float32)
        self.na = 0 if self.A is None else self.A.shape[1]
        self.opt = options(**kw)
        self.ctx = _lib.ms_create(self.V.ctypes.data_as(_F), len(self.V),
                                  None if self.A is None else self.A.ctypes.data_as(_F), self.na,
                                  self.I.ctypes.data_as(_U), len(self.I), ctypes.byref(self.opt))
        if not self.ctx:
            raise ValueError("ms_create failed (bad input or out of memory)")

    def run_to(self, target_tris, max_error=-1.0):
        return _lib.ms_run(self.ctx, int(target_tris) * 3, max_error) // 3

    def set_mode(self, seams=None, placement=None):
        _lib.ms_set_mode(self.ctx, -1 if seams is None else SEAMS[seams], -1 if placement is None else PLACE[placement])

    def export(self, compact=True):
        n = _lib.ms_index_count(self.ctx)
        idx = np.zeros(n, np.uint32)
        _lib.ms_get_indices(self.ctx, idx.ctypes.data_as(_U))
        Vo = np.zeros_like(self.V)
        Ao = None if self.A is None else np.zeros_like(self.A)
        _lib.ms_get_vertices(self.ctx, Vo.ctypes.data_as(_F), None if Ao is None else Ao.ctypes.data_as(_F))
        F = idx.reshape(-1, 3).astype(np.int64)
        if not compact:
            return {"V": Vo, "A": Ao, "F": F}
        used, inv = np.unique(F.ravel(), return_inverse=True)
        return {"V": Vo[used].astype(float), "A": None if Ao is None else Ao[used].astype(float),
                "F": inv.reshape(-1, 3), "src_index": used}

    def run(self, targets):
        out = []
        for t in sorted(targets, reverse=True):
            self.run_to(t)
            out.append(self.export())
        return out

    @property
    def last_error(self):
        return _lib.ms_last_error(self.ctx)

    def __del__(self):
        if getattr(self, "ctx", None):
            _lib.ms_destroy(self.ctx)
            self.ctx = None
