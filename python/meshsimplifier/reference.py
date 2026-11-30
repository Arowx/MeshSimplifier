"""
MeshSimplifier reference implementation in Python/numpy (slow; for research and testing).
The C library (src/meshsimplifier.c, Python access via meshsimplifier.native) is the fast one.

One edge-collapse engine with pluggable pieces so different research ideas can
be compared on equal footing:

  quadric   'plane'  Garland & Heckbert 1997 area-weighted plane quadrics
            'prob'   Trettner & Kobbelt 2020 probabilistic plane quadrics
  line_w    > 0      Liu, Rahimzadeh & Zordan 2025 line-quadric regulariser
  seams     'ignore' collapse anywhere; attributes are whatever survives (naive)
            'protect' wedge-aware: UV/normal seams and open borders only collapse
                      along themselves (meshoptimizer-style vertex kinds, but derived
                      generically from a wedge mapping test)
  placement 'endpoint' half-edge collapse: output re-uses the input vertex buffer
            'optimal'  QEM-optimal position (+ UV/normal re-interpolation when
                       seams='protect', only for interior, single-wedge vertices)

Input is a *render* mesh: positions, per-vertex attributes (uv, normal …) and an
index buffer, i.e. exactly what a game engine has. Vertices that share a position
but differ in attributes are "wedges" of the same geometric vertex.
"""
import heapq
import time
import numpy as np


# ----------------------------------------------------------------------------- helpers
def _weld(V, eps):
    q = np.round(V / eps).astype(np.int64)
    _, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
    return V[first].astype(np.float64).copy(), inv.ravel()


def _plane_Q(n, d):
    h = np.array([n[0], n[1], n[2], d])
    return np.outer(h, h)


def _face_quadrics(P, F, mode, sigma_p, sigma_n):
    a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
    cr = np.cross(b - a, c - a)
    ln = np.linalg.norm(cr, axis=1)
    area = 0.5 * ln
    n = cr / np.maximum(ln, 1e-30)[:, None]
    m = len(F)
    Q = np.zeros((m, 4, 4))
    if mode == "plane":
        d = -(n * a).sum(1)
        h = np.concatenate([n, d[:, None]], 1)
        Q = h[:, :, None] * h[:, None, :]
    else:  # probabilistic plane quadric, isotropic Gaussian noise (TK20 eq. for plane quadrics)
        p = (a + b + c) / 3.0
        sp2, sn2 = sigma_p ** 2, sigma_n ** 2
        A = n[:, :, None] * n[:, None, :] + sn2 * np.eye(3)[None]
        nTp = (n * p).sum(1)
        bvec = n * nTp[:, None] + sn2 * p
        cval = nTp ** 2 + sn2 * (p * p).sum(1) + sp2 * (n * n).sum(1) + 3 * sn2 * sp2
        Q[:, :3, :3] = A
        Q[:, :3, 3] = -bvec
        Q[:, 3, :3] = -bvec
        Q[:, 3, 3] = cval
    return Q * area[:, None, None], area, n


def _tri_normal(a, b, c):
    return np.cross(b - a, c - a)


# ----------------------------------------------------------------------------- engine
class Simplifier:
    def __init__(self, V, F, attrs=None, *, quadric="plane", line_w=0.0, seams="protect",
                 placement="endpoint", border_w=10.0, seam_w=10.0, flip_dot=0.2,
                 sigma_p_rel=0.05, sigma_n=0.05, weld_rel=1e-5, attr_w=1.0, attr_dims=2):
        V = np.asarray(V, np.float64)
        F = np.asarray(F, np.int64)
        self.nv_render = len(V)
        self.attrs = None if attrs is None else np.array(attrs, np.float64)
        diag = np.linalg.norm(V.max(0) - V.min(0))
        self.diag = diag
        P, pid = _weld(V, max(diag * weld_rel, 1e-12))
        self.P = P
        self.wedge_pid = pid                       # render vertex -> geometric vertex
        self.seams, self.placement, self.flip_dot = seams, placement, flip_dot
        self.attr_w, self.attr_dims = attr_w, attr_dims
        FP = pid[F]
        good = (FP[:, 0] != FP[:, 1]) & (FP[:, 1] != FP[:, 2]) & (FP[:, 0] != FP[:, 2])
        FP, F = FP[good], F[good]
        self.faces = FP.tolist()                  # geometric indices
        self.wedges = F.tolist()                  # render indices per corner
        self.falive = [True] * len(FP)
        self.nfaces = len(FP)
        nP = len(P)
        self.vfaces = [set() for _ in range(nP)]
        for fi, f in enumerate(self.faces):
            for v in f:
                self.vfaces[v].add(fi)
        self.valive = [len(s) > 0 for s in self.vfaces]
        self.version = [0] * nP

        # quadrics
        el = np.linalg.norm(P[FP[:, 0]] - P[FP[:, 1]], axis=1).mean()
        Qf, area, fn = _face_quadrics(P, FP, quadric, sigma_p_rel * el, sigma_n)
        Q = np.zeros((nP, 4, 4))
        for k in range(3):
            np.add.at(Q, FP[:, k], Qf)
        if line_w > 0:  # Liu et al. 2025: two orthogonal planes containing the vertex normal
            vn = np.zeros((nP, 3)); va = np.zeros(nP)
            for k in range(3):
                np.add.at(vn, FP[:, k], fn * area[:, None])
                np.add.at(va, FP[:, k], area / 3.0)
            vn /= np.maximum(np.linalg.norm(vn, axis=1), 1e-30)[:, None]
            ax = np.eye(3)[np.argmin(np.abs(vn), axis=1)]
            x = ax - vn * (ax * vn).sum(1)[:, None]
            x /= np.maximum(np.linalg.norm(x, axis=1), 1e-30)[:, None]
            y = np.cross(vn, x)
            for t in (x, y):
                d = -(t * P).sum(1)
                h = np.concatenate([t, d[:, None]], 1)
                Q += (line_w * va)[:, None, None] * (h[:, :, None] * h[:, None, :])
        # constraint planes on open borders (and on attribute seams when protecting them)
        for fi, (f, w) in enumerate(zip(self.faces, self.wedges)):
            for k in range(3):
                a, b = f[k], f[(k + 1) % 3]
                kind = self._edge_kind(a, b)
                if kind == 0:
                    continue
                wgt = border_w if kind == 1 else (seam_w if seams in ("protect", "soft") else 0.0)
                if wgt == 0:
                    continue
                e = P[b] - P[a]
                m = np.cross(e, fn[fi])
                ln = np.linalg.norm(m)
                if ln < 1e-30:
                    continue
                m /= ln
                Qe = _plane_Q(m, -m.dot(P[a])) * (wgt * e.dot(e))
                Q[a] += Qe; Q[b] += Qe
        self.Q = Q
        self.heap = []
        self._attr_updates = {}
        self._ctr = 0
        for v in range(nP):
            if self.valive[v]:
                for w in self._neighbors(v):
                    if w > v:
                        self._push(v, w)

    # ---- topology queries
    def _neighbors(self, v):
        s = set()
        for fi in self.vfaces[v]:
            s.update(self.faces[fi])
        s.discard(v)
        return s

    def _corner(self, fi, v):
        f = self.faces[fi]
        return self.wedges[fi][f.index(v)]

    def _edge_kind(self, a, b):
        """0 interior, 1 open border / non-manifold, 2 attribute seam."""
        ef = self.vfaces[a] & self.vfaces[b]
        if len(ef) != 2:
            return 1
        f1, f2 = tuple(ef)
        if self._corner(f1, a) != self._corner(f2, a) or self._corner(f1, b) != self._corner(f2, b):
            return 2
        return 0

    def _is_border_vertex(self, v):
        for w in self._neighbors(v):
            if len(self.vfaces[v] & self.vfaces[w]) == 1:
                return True
        return False

    def _wedge_map(self, v, u):
        """Map each wedge of v onto a wedge of u through the faces of edge (u,v).
        Returns (mapping, ok) where ok is False if some wedge is unmapped/conflicting."""
        mp, ok = {}, True
        for fi in self.vfaces[v] & self.vfaces[u]:
            wv, wu = self._corner(fi, v), self._corner(fi, u)
            if wv in mp and mp[wv] != wu:
                ok = False
            mp.setdefault(wv, wu)
        for fi in self.vfaces[v]:
            if self._corner(fi, v) not in mp:
                ok = False
                break
        return mp, ok

    def _seam_penalty(self, v, u):
        """'soft' seams: cost of attribute jumps when v's wedges have no clean partner on u."""
        if self.attrs is None:
            return 0.0, {}
        A = self.attrs[:, :self.attr_dims]
        mp = {}
        pen = 0.0
        uw = list({self._corner(fi, u) for fi in self.vfaces[u]})
        seen = {}
        for fi in self.vfaces[v] & self.vfaces[u]:
            wv, wu = self._corner(fi, v), self._corner(fi, u)
            if wv in seen and seen[wv] != wu:
                pen += float(((A[seen[wv]] - A[wu]) ** 2).sum())
            seen.setdefault(wv, wu)
        mp.update(seen)
        for fi in self.vfaces[v]:
            wv = self._corner(fi, v)
            if wv not in mp:
                d = [float(((A[wv] - A[w]) ** 2).sum()) for w in uw]
                k = int(np.argmin(d))
                mp[wv] = uw[k]
                pen += d[k]
        if pen == 0.0:
            return 0.0, mp
        ring = 0.0
        P = self.P
        for fi in self.vfaces[v]:
            f = self.faces[fi]
            ring += 0.5 * np.linalg.norm(_tri_normal(P[f[0]], P[f[1]], P[f[2]]))
        return self.attr_w * pen * ring * self.diag ** 2, mp

    def _num_wedges(self, v):
        return len({self._corner(fi, v) for fi in self.vfaces[v]})

    # ---- planning
    def _err(self, Q, p):
        h = np.array([p[0], p[1], p[2], 1.0])
        return float(h @ Q @ h)

    def _allowed(self, v, u):
        """May geometric vertex v be removed by collapsing into u?"""
        if self.seams == "ignore":
            return True
        if self._is_border_vertex(v) and len(self.vfaces[v] & self.vfaces[u]) != 1:
            return False
        if self.seams == "soft":
            return True
        return self._wedge_map(v, u)[1]

    def _plan(self, a, b):
        Q = self.Q[a] + self.Q[b]
        P = self.P
        best = None
        free = False
        if self.placement == "optimal":
            if self.seams == "ignore":
                free = True
            else:
                free = (self._num_wedges(a) == 1 and self._num_wedges(b) == 1 and
                        not self._is_border_vertex(a) and not self._is_border_vertex(b))
        if free:
            cands = [P[a], P[b], 0.5 * (P[a] + P[b])]
            A = Q[:3, :3]
            try:
                if abs(np.linalg.det(A)) > 1e-12 * (np.trace(A) ** 3 + 1e-300):
                    cands.append(np.linalg.solve(A, -Q[:3, 3]))
            except np.linalg.LinAlgError:
                pass
            for p in cands:
                e = self._err(Q, p)
                if best is None or e < best[0]:
                    best = (e, a, b, p)
            return best
        for keep, rem in ((a, b), (b, a)):
            if self._allowed(rem, keep):
                e = self._err(Q, P[keep])
                if self.seams == "soft":
                    e += self._seam_penalty(rem, keep)[0]
                if best is None or e < best[0]:
                    best = (e, keep, rem, P[keep].copy())
        return best

    def _push(self, a, b):
        pl = self._plan(a, b)
        if pl is None:
            return
        e, keep, rem, p = pl
        self._ctr += 1
        heapq.heappush(self.heap, (max(e, 0.0), self._ctr, keep, rem, p,
                                   self.version[keep], self.version[rem]))

    # ---- validity & collapse
    def _valid(self, u, v, p):
        ef = self.vfaces[u] & self.vfaces[v]
        if not ef or len(ef) > 2:
            return False
        opp = set()
        for fi in ef:
            opp.update(self.faces[fi])
        opp -= {u, v}
        if (self._neighbors(u) & self._neighbors(v)) != opp:
            return False
        if len(ef) == 2 and self._is_border_vertex(u) and self._is_border_vertex(v):
            return False
        if self.seams != "ignore" and not self._allowed(v, u):
            return False
        P = self.P
        moved = {v: p, u: p}
        for x in (u, v):
            for fi in self.vfaces[x] - ef:
                f = self.faces[fi]
                old = [P[i] for i in f]
                new = [moved.get(i, P[i]) for i in f]
                no = _tri_normal(*old)
                nn = _tri_normal(*new)
                lo, ln = np.linalg.norm(no), np.linalg.norm(nn)
                if ln < 1e-14 * self.diag ** 2:
                    return False
                if no.dot(nn) < self.flip_dot * lo * ln:
                    return False
        return True

    def _interp_attrs(self, u, v, p):
        """Barycentric re-interpolation of u's single wedge at new position p."""
        if self.attrs is None:
            return
        best = None
        P = self.P
        for fi in self.vfaces[u] | self.vfaces[v]:
            f = self.faces[fi]
            a, b, c = P[f[0]], P[f[1]], P[f[2]]
            v0, v1, v2 = b - a, c - a, p - a
            d00, d01, d11 = v0 @ v0, v0 @ v1, v1 @ v1
            d20, d21 = v2 @ v0, v2 @ v1
            den = d00 * d11 - d01 * d01
            if abs(den) < 1e-30:
                continue
            l1 = (d11 * d20 - d01 * d21) / den
            l2 = (d00 * d21 - d01 * d20) / den
            bc = np.array([1 - l1 - l2, l1, l2])
            score = bc.min()
            if best is None or score > best[0]:
                best = (score, fi, bc)
        if best is None:
            return
        _, fi, bc = best
        bc = np.clip(bc, 0, None); bc /= bc.sum()
        w = self.wedges[fi]
        val = bc[0] * self.attrs[w[0]] + bc[1] * self.attrs[w[1]] + bc[2] * self.attrs[w[2]]
        wu = self._corner(next(iter(self.vfaces[u])), u)
        self.attrs[wu] = val  # in place, so later interpolations see it (matches the C port)

    def _collapse(self, u, v, p):
        ef = self.vfaces[u] & self.vfaces[v]
        mp = self._seam_penalty(v, u)[1] if self.seams == "soft" else self._wedge_map(v, u)[0]
        if self.placement == "optimal" and self.seams != "ignore" and not np.allclose(p, self.P[u]):
            self._interp_attrs(u, v, p)
        fallback = next(iter(mp.values())) if mp else None
        for fi in ef:
            self.falive[fi] = False
            for x in self.faces[fi]:
                self.vfaces[x].discard(fi)
            self.nfaces -= 1
        for fi in list(self.vfaces[v]):
            f = self.faces[fi]
            k = f.index(v)
            f[k] = u
            wv = self.wedges[fi][k]
            self.wedges[fi][k] = mp.get(wv, fallback if fallback is not None else wv)
            self.vfaces[u].add(fi)
        self.vfaces[v].clear()
        self.valive[v] = False
        self.P[u] = p
        self.Q[u] = self.Q[u] + self.Q[v]
        self.version[u] += 1
        self.version[v] += 1
        for w in self._neighbors(u):
            self._push(u, w)

    # ---- driver
    def set_mode(self, seams=None, placement=None):
        """Switch seam/placement policy mid-chain (e.g. 'protect' for near LODs, then 'soft').
        Rebuilds the collapse queue from the current mesh; quadrics carry over."""
        if seams is not None:
            self.seams = seams
        if placement is not None:
            self.placement = placement
        self.heap = []
        for v in range(len(self.P)):
            if self.valive[v]:
                self.version[v] += 1
        for v in range(len(self.P)):
            if self.valive[v]:
                for w in self._neighbors(v):
                    if w > v:
                        self._push(v, w)

    def run(self, targets, max_error=None):
        """targets: iterable of triangle counts (descending). Returns list of snapshots."""
        out = []
        t0 = time.perf_counter()
        for tgt in sorted(targets, reverse=True):
            while self.nfaces > tgt and self.heap:
                e, _, u, v, p, vu, vv = heapq.heappop(self.heap)
                if not (self.valive[u] and self.valive[v]) or self.version[u] != vu or self.version[v] != vv:
                    continue
                if max_error is not None and e > max_error:
                    self.heap.clear(); break
                if not self._valid(u, v, p):
                    continue
                self._collapse(u, v, p)
            snap = self.export()
            snap["time"] = time.perf_counter() - t0
            snap["target"] = tgt
            out.append(snap)
        return out

    def export(self):
        """Compact render mesh (positions, attrs, indices) for the current state."""
        idx = np.array([w for w, a in zip(self.wedges, self.falive) if a], np.int64).reshape(-1, 3)
        used, inv = np.unique(idx.ravel(), return_inverse=True)
        Vout = self.P[self.wedge_pid[used]]
        Aout = None
        if self.attrs is not None:
            Aout = self.attrs[used].copy()
            if self._attr_updates:
                pos = {w: i for i, w in enumerate(used)}
                for w, val in self._attr_updates.items():
                    if w in pos:
                        Aout[pos[w]] = val
        return {"V": Vout, "A": Aout, "F": inv.reshape(-1, 3), "src_index": used}


# ----------------------------------------------------------------------------- vertex clustering
def cluster_simplify(V, F, attrs, target_tris, iters=18):
    """Rossignac–Borrel style uniform-grid vertex clustering (the 'sloppy' baseline).
    Each render vertex keeps its own attributes; positions snap to the cell's mean."""
    V = np.asarray(V, float); F = np.asarray(F)
    lo, hi = V.min(0), V.max(0)
    ext = (hi - lo).max()

    def do(res):
        cell = np.floor((V - lo) / ext * res * 0.99999).astype(np.int64)
        key = (cell[:, 0] * (res + 1) + cell[:, 1]) * (res + 1) + cell[:, 2]
        _, cid = np.unique(key, return_inverse=True)
        C = F.copy()
        cf = cid[C]
        keep = (cf[:, 0] != cf[:, 1]) & (cf[:, 1] != cf[:, 2]) & (cf[:, 0] != cf[:, 2])
        return keep, cid

    a, b = 1, 4096
    best = None
    for _ in range(iters):
        r = (a + b) // 2
        keep, cid = do(r)
        if keep.sum() > target_tris:
            b = r
        else:
            a = r; best = (keep, cid)
        if b - a <= 1:
            break
    if best is None:
        best = do(a)
    keep, cid = best
    cnt = np.bincount(cid)
    mean = np.zeros((cid.max() + 1, 3))
    np.add.at(mean, cid, V)
    mean /= cnt[:, None]
    Fk = F[keep]
    used, inv = np.unique(Fk.ravel(), return_inverse=True)
    return {"V": mean[cid[used]], "A": None if attrs is None else np.asarray(attrs)[used],
            "F": inv.reshape(-1, 3)}
