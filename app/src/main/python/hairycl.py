"""Read the hair simulation out of a 2K26 .ycl (the S_Hair proxy: which particles are pinned to the head and which hang free, and how the
cage is connected) and turn it into a "freedom" value per proxy vertex: 0 = pinned (stays on the head), 1 = far from any pinned particle
(swings freely).  hairphys.skin() uses it so the 2K14 hair moves where the 2K26 hair moves.  Uses the block reader of Physics2580Studio (GPL-3.0, physics.py)."""
import os, struct, glob
from collections import defaultdict, deque
import numpy as np
import physics

KIND_WRAPPER = 62


def find_ycl(path):
    d = os.path.dirname(path)
    for dd in (d, os.path.dirname(d)):
        f = sorted(glob.glob(os.path.join(glob.escape(dd), '*.ycl')))
        if f: return f[0]
    return None


def _faces(b20):
    n_faces, n_verts, s1, s2 = struct.unpack_from('<4I', b20.head, 16)
    body = bytes(b20.body); counts = body[:n_faces]; o = (n_faces + 3) // 4 * 4
    idx = struct.unpack_from('<%dI' % sum(counts), body, o); faces, k = [], 0
    for c in counts: faces.append(idx[k:k + c]); k += c
    return faces


def freedom(ycl_path):
    """-> {group name: float array (vertices of that proxy mesh)}"""
    data = open(ycl_path, 'rb').read(); saved = physics.CONTAINERS
    physics.CONTAINERS = set(saved) | {KIND_WRAPPER}
    try:
        root, _ = physics.read_blocks(data); objects = physics.names(root, 23); out = {}
        for sim in [c for c in root.children if c.kind == 5]:
            if any(sim.walk(17)): continue                                          # a proxy simulation (S_...), not a mesh bound to one
            try:
                P = sim.get(20); wrap = sim.children[0]; kids = {}
                for c in wrap.children: kids.setdefault(c.kind, []).append(c)
                k6, k8, k19 = kids[6][0], kids[8][0], kids[19][0]
                V = next(k6.walk(7)).get(16); faces = _faces(next(k19.walk(20)))
                p2v = list(struct.unpack('<%dI' % P, bytes(k8.body)[:4 * P]))
                rec = {}
                for r in kids[31][0].children[0].children: rec.setdefault(r.kind, []).append(r)
                pinned = struct.unpack('<%dI' % rec[11][0].count, bytes(rec[11][0].body)[:4 * rec[11][0].count])
                adj = defaultdict(set)
                for f in faces:
                    for i in range(len(f)): adj[f[i]].add(f[(i + 1) % len(f)]); adj[f[(i + 1) % len(f)]].add(f[i])
                dist = np.full(V, -1.0); q = deque()
                for p in pinned:
                    v = p2v[p]
                    if dist[v] < 0: dist[v] = 0; q.append(v)
                while q:
                    u = q.popleft()
                    for w in adj[u]:
                        if dist[w] < 0: dist[w] = dist[u] + 1; q.append(w)
                if (dist >= 0).sum() == 0: continue
                top = np.percentile(dist[dist >= 0], 90); top = max(top, 1.0)
                f = np.where(dist < 0, 1.0, np.clip(dist / top, 0, 1))                  # a piece with no pinned particle hangs free
                out[objects[sim.get(16)]] = f
            except Exception as ex:
                out['!' + str(ex)] = np.zeros(0)
        return out
    finally:
        physics.CONTAINERS = saved
