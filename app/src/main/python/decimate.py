"""Quadric edge-collapse decimation that only collapses an edge onto one of its own end vertices, so every
vertex keeps its exact UV / normal / skin weights.  Open boundaries (and UV seams, which are boundaries once vertices
are welded on position+UV) are protected with extra boundary quadrics."""
import heapq, numpy as np


def weld(keys, tris):
    """keys (n,k) float/int rows; returns (first_index_of_each_unique, remapped_tris)"""
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    order = np.argsort(first); rank = np.empty(len(first), int); rank[order] = np.arange(len(first))
    return first[order], rank[inv][tris]


def decimate(pos, tris, target_tris, boundary_w=60.0, flip_dot=0.1):
    """-> new tris (indices into the SAME vertex arrays; unused vertices are simply no longer referenced)"""
    pos = np.asarray(pos, float); F = np.asarray(tris, int).copy(); n = len(pos)
    if len(F) <= target_tris: return F
    alive_f = np.ones(len(F), bool)
    vf = [set() for _ in range(n)]
    for fi, f in enumerate(F):
        for v in f: vf[v].add(fi)
    # --- quadrics
    p0, p1, p2 = pos[F[:, 0]], pos[F[:, 1]], pos[F[:, 2]]
    nr = np.cross(p1 - p0, p2 - p0); ln = np.linalg.norm(nr, axis=1); nz = ln > 1e-12
    nn = np.where(nz[:, None], nr / np.maximum(ln, 1e-12)[:, None], 0); area = ln / 2
    pl = np.concatenate([nn, -(nn * p0).sum(1, keepdims=True)], 1)
    Q = np.zeros((n, 4, 4))
    qf = (pl[:, :, None] * pl[:, None, :]) * area[:, None, None]
    for k in range(3): np.add.at(Q, F[:, k], qf)
    # boundary edges: used by exactly one face
    ec = {}
    for fi, f in enumerate(F):
        for a, b in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
            k = (a, b) if a < b else (b, a); ec.setdefault(k, []).append(fi)
    for (a, b), fl in ec.items():
        if len(fl) != 1: continue
        e = pos[b] - pos[a]; el = np.linalg.norm(e)
        if el < 1e-12: continue
        side = np.cross(e / el, nn[fl[0]]); side /= max(np.linalg.norm(side), 1e-12)
        pe = np.append(side, -side @ pos[a]); qe = np.outer(pe, pe) * boundary_w * el * el
        Q[a] += qe; Q[b] += qe
    h = np.ones((n, 4)); h[:, :3] = pos
    stamp = np.zeros(n, int); alive_v = np.zeros(n, bool); alive_v[np.unique(F)] = True
    heap = []

    def cost(a, b):                                    # collapse a -> b (a disappears)
        Qs = Q[a] + Q[b]; return float(h[b] @ Qs @ h[b])

    def push(a, b): heapq.heappush(heap, (cost(a, b), a, b, stamp[a], stamp[b]))
    for (a, b) in ec: push(a, b); push(b, a)
    nf = int(alive_f.sum())

    def flips(a, b):
        for fi in vf[a]:
            f = F[fi]
            if b in f: continue
            q = [pos[v] if v != a else pos[b] for v in f]
            n1 = np.cross(pos[f[1]] - pos[f[0]], pos[f[2]] - pos[f[0]]); n2 = np.cross(q[1] - q[0], q[2] - q[0])
            l1, l2 = np.linalg.norm(n1), np.linalg.norm(n2)
            if l1 < 1e-12: continue
            if l2 < 1e-12 or (n1 @ n2) / (l1 * l2) < flip_dot: return True
        return False

    while nf > target_tris and heap:
        c, a, b, sa, sb = heapq.heappop(heap)
        if not (alive_v[a] and alive_v[b]) or stamp[a] != sa or stamp[b] != sb: continue
        if not (vf[a] & vf[b]): continue
        if flips(a, b): continue
        for fi in list(vf[a]):
            f = F[fi]
            if b in f:                                    # degenerate: dies
                alive_f[fi] = False; nf -= 1
                for v in f: vf[v].discard(fi)
            else:
                F[fi][list(f).index(a)] = b; vf[b].add(fi)
        vf[a] = set(); alive_v[a] = False; Q[b] += Q[a]; stamp[b] += 1
        nb = set()
        for fi in vf[b]: nb.update(int(v) for v in F[fi])
        nb.discard(b)
        for v in nb: stamp[v] += 0; push(b, v); push(v, b)
    return F[alive_f]
