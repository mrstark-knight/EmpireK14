"""Built-in 3D viewer core: scene loading (2K19 packs, 2K26 mods) + a numpy z-buffer renderer. No GUI toolkit needed.

Coordinates are the game's: x right (the character's left is +x), y DOWN (head is about y = -180), the character faces -z.
CLI snapshot:  python viewer_core.py --pack ported.pac --out view.png [--yaw 30 --pitch 5]
"""
import os, struct, math
import numpy as np
from PIL import Image

MAX_TEX = 1024
NEAR = 1.0


# ===================================================================================== scene
class SceneMesh:
    def __init__(self, name, pos, nrm, uv, tris, tex=None, alpha=None, color=(150, 120, 105), winding=-1, visible=True, group='', info='', vcol=None):
        self.vcol = vcol
        self.name, self.pos, self.nrm, self.uv, self.tris = name, pos, nrm, uv, tris
        self.tex, self.alpha, self.color, self.winding, self.visible, self.group, self.info = tex, alpha, color, winding, visible, group, info


def _small(im, mx=MAX_TEX):
    if max(im.size) > mx:
        s = mx / max(im.size); im = im.resize((max(4, int(im.size[0] * s)), max(4, int(im.size[1] * s))), Image.BILINEAR)
    return im


def strip_tris(x, p):
    """all triangles of a 2K19 mesh (strips decoded with global parity, degenerates dropped) as an (T,3) int array in the reader's orientation"""
    w = p['w']; ip = w[39] + 8; out = []
    for j in range(max(1, p['nstrips'])):
        q = ip + 12 * j; cnt = struct.unpack_from('>I', x, q + 4)[0]; ptr = struct.unpack_from('>I', x, q + 8)[0] + 8
        idx = np.frombuffer(x, dtype='>u2', count=cnt, offset=ptr).astype(np.int64)
        if len(idx) < 3: continue
        a, b, c = idx[:-2], idx[1:-1], idx[2:]; even = (np.arange(len(a)) % 2 == 0)
        t = np.stack([np.where(even, a, b), np.where(even, b, a), c], 1)
        out.append(t[(a != b) & (b != c) & (a != c)])
    return np.concatenate(out) if out else np.zeros((0, 3), np.int64)


def scene_from_pack(path, log=print):
    """every visible mesh of a 2K19 .pac, with its textures"""
    from pac19 import read_pac, inflate
    from jboy19 import read_jboy, mesh_arrays
    import textures as TX
    from engine import mesh_params
    _, members = read_pac(path)
    blobs = [inflate(m) for m in members]
    texbin = {}
    for b in blobs:
        if TX.is_texture_member(b):
            for n, d in TX.parse_table(b)[1]: texbin[n] = d
    cache = {}

    def tex(name, want_alpha=False):
        key = (name, want_alpha)
        if key not in cache:
            try:
                im = _small(TX.decode(texbin[name]))
                a = np.asarray(im)
                cache[key] = (a[..., :3].copy(), (a[..., 3] / 255.0).astype(np.float32) if want_alpha and a[..., 3].std() > 20 else None)
            except Exception:
                cache[key] = (None, None)
        return cache[key]

    scene = []
    for mi, x in enumerate(blobs):
        if x[:4] != b'JBOY': continue
        try: pm = read_jboy(x)
        except Exception: continue
        for i, p in enumerate(pm['meshes']):
            if p['n'] <= 3: continue                                   # hidden placeholder meshes
            pos, nrm, uv, _, _ = mesh_arrays(x, pm, i)
            tris = strip_tris(x, p)
            prm = {n: (pm['tex'][v] if 0 <= v < pm['ntex'] else None) for n, t, v in mesh_params(x, p) if t == 15}
            card = p['shader'] in ('yCS_hair', 'yCS_trans')
            col, _ = tex(prm.get('g_mDiffusePrm'), False) if prm.get('g_mDiffusePrm') in texbin else (None, None)
            alpha = tex(prm.get('g_mTNmlMapPrm'), True)[1] if card and prm.get('g_mTNmlMapPrm') in texbin else None
            flat = (150, 120, 105)
            if col is None and prm.get('g_mDiffusePrm') is not None: flat = (120, 120, 125)
            vis = p['shader'] not in ('yDefault',)
            scene.append(SceneMesh('%d: %s  [%s]  %d verts' % (mi, p['group'], p['shader'], p['n']), pos, nrm, uv, tris, col, alpha, flat, -1, vis, p['group'],
                                   'member %d, %d triangles, tex %s' % (mi, len(tris), prm.get('g_mDiffusePrm'))))
    log('viewer: %d meshes from %s' % (len(scene), os.path.basename(path)))
    return scene


def scene_from_mod(mod, sel=None, log=print):
    """meshes of a 2K26 mod. sel = list of dicts {sm, role} (as in the GUI) or None for every mesh the tool would use by default"""
    import textures as TX
    import engine
    items = sel if sel is not None else [dict(sm=m, role=m.role) for m in mod.meshes if m.tris > 0]
    scene = []; cache = {}
    for it in items:
        sm = it['sm']; mc = sm.mcd; k = sm.k
        pos = mc.stream(k, 'POSITION')
        if pos is None: continue
        pos = pos.astype(float); nrm = mc.stream(k, 'NORMAL'); nrm = np.tile([0, 1., 0], (len(pos), 1)) if nrm is None else nrm.astype(float)
        uv = mc.stream(k, 'TEXCOORD'); uv = np.zeros((len(pos), 2)) if uv is None else uv[:, :2].astype(float)
        lod = [l for l in mc.lods[0] if l['mesh'] == k]
        if not lod: continue
        tris = lod[0]['tri']; role = it.get('role', sm.role); tex = alpha = vcol = None; color = (150, 150, 155)
        card = role in ('hair', 'beard')
        try:
            if card:
                col = [st['a'] for st in mc.meshes[k]['streams'] if st['sem'] == 'COLOR']
                if col:
                    vcol = np.clip(255.0 * np.power(col[0][:, :3].astype(float) / 255.0, 1 / 2.2), 0, 255).astype(np.float32)
                    color = tuple(int(v) for v in np.median(vcol, axis=0))
                rp = engine.find_texture(sm, engine.RAI_KINDS) or engine.find_texture(sm, engine.MASK_KINDS)
                if rp:
                    key = ('a', rp)
                    if key not in cache:
                        a = np.asarray(_small(TX.decode(open(rp, 'rb').read())))
                        cache[key] = (a[..., 1] / 255.0).astype(np.float32) if 'rai' in rp.lower() else (a[..., 3] / 255.0).astype(np.float32)
                    alpha = cache[key]
            else:
                cp = engine.find_texture(sm, engine.COLOR_KINDS)
                if cp:
                    key = ('c', cp)
                    if key not in cache: cache[key] = np.asarray(_small(TX.decode(open(cp, 'rb').read())).convert('RGB'))
                    tex = cache[key]
        except Exception as e:
            log('viewer: texture problem on %s (%s)' % (sm.material, e))
        scene.append(SceneMesh('%s: %s  [%s]  %d verts' % (os.path.basename(os.path.dirname(sm.path)) if sm.kind == 'attire' else 'base', sm.material, role, sm.n),
                               pos, nrm, uv, tris, tex, alpha, color, +1, True, sm.material, sm.rel, vcol))
    log('viewer: %d meshes from the mod' % len(scene))
    return scene


def scene_bounds(scene):
    """centre and size of the character: ignores tiny helper meshes and anything far from the biggest mesh (ground planes etc.)"""
    ms = [m for m in scene if m.visible and len(m.pos) >= 200] or [m for m in scene if m.visible and len(m.pos)]
    if not ms: return np.zeros(3), 100.0
    big = max(ms, key=lambda m: len(m.pos)); bc = (big.pos.min(0) + big.pos.max(0)) / 2; bs = float(np.linalg.norm(big.pos.max(0) - big.pos.min(0)))
    ms = [m for m in ms if np.linalg.norm((m.pos.min(0) + m.pos.max(0)) / 2 - bc) < 2.5 * bs] or [big]
    lo = np.min([m.pos.min(0) for m in ms], axis=0); hi = np.max([m.pos.max(0) for m in ms], axis=0)
    return (lo + hi) / 2, float(np.linalg.norm(hi - lo))


# ===================================================================================== camera + renderer
class Camera:
    def __init__(self):
        self.yaw = 0.0; self.pitch = 0.0; self.dist = 300.0; self.target = np.zeros(3); self.fov = 32.0

    def fit(self, scene):
        c, size = scene_bounds(scene); self.target = c.copy(); self.dist = size * 1.35 / (2 * math.tan(math.radians(self.fov / 2)))

    def matrix(self):
        cy, sy, cp, sp = math.cos(self.yaw), math.sin(self.yaw), math.cos(self.pitch), math.sin(self.pitch)
        Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]]); Rx = np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
        return Rx @ Ry

    def world_position(self):
        R = self.matrix(); q = np.array([self.target[0], -self.target[1], self.target[2]]) - R.T @ np.array([0, 0, self.dist])
        return np.array([q[0], -q[1], q[2]])


def _coverage(S, Zc, W, H):
    """yield (tri_index, px, py, l0, l1, l2, depth) for every pixel centre covered by a triangle (perspective-correct barycentrics)"""
    x = S[:, :, 0]; y = S[:, :, 1]
    xmin = np.maximum(np.floor(x.min(1)), 0).astype(np.int64); xmax = np.minimum(np.ceil(x.max(1)), W - 1).astype(np.int64)
    ymin = np.maximum(np.floor(y.min(1)), 0).astype(np.int64); ymax = np.minimum(np.ceil(y.max(1)), H - 1).astype(np.int64)
    ok = (xmax >= xmin) & (ymax >= ymin)
    den_all = (y[:, 1] - y[:, 2]) * (x[:, 0] - x[:, 2]) + (x[:, 2] - x[:, 1]) * (y[:, 0] - y[:, 2])
    ok &= np.abs(den_all) > 1e-9
    size = np.maximum(xmax - xmin + 1, ymax - ymin + 1)
    bounds = [0, 3, 6, 12, 24, 48, 10 ** 9]
    for lo, hi in zip(bounds[:-1], bounds[1:]):
        ids = np.nonzero(ok & (size > lo) & (size <= hi))[0]
        if not len(ids): continue
        k = int(min(hi, size[ids].max()))
        chunk = max(1, 1_500_000 // (k * k))
        off = np.arange(k)
        for c0 in range(0, len(ids), chunk):
            t = ids[c0:c0 + chunk]
            px = xmin[t][:, None, None] + off[None, None, :] + 0.5 + np.zeros((1, k, 1))
            py = ymin[t][:, None, None] + off[None, :, None] + 0.5 + np.zeros((1, 1, k))
            x0, x1, x2 = (x[t, i][:, None, None] for i in range(3)); y0, y1, y2 = (y[t, i][:, None, None] for i in range(3)); den = den_all[t][:, None, None]
            l0 = ((y1 - y2) * (px - x2) + (x2 - x1) * (py - y2)) / den; l1 = ((y2 - y0) * (px - x2) + (x0 - x2) * (py - y2)) / den; l2 = 1 - l0 - l1
            inside = (l0 >= -1e-5) & (l1 >= -1e-5) & (l2 >= -1e-5) & (px - 0.5 <= xmax[t][:, None, None]) & (py - 0.5 <= ymax[t][:, None, None])
            ti, yy, xx = np.nonzero(inside)
            if not len(ti): continue
            a0, a1, a2 = l0[inside], l1[inside], l2[inside]; tt = t[ti]
            iz0, iz1, iz2 = 1.0 / Zc[tt, 0], 1.0 / Zc[tt, 1], 1.0 / Zc[tt, 2]
            w0, w1, w2 = a0 * iz0, a1 * iz1, a2 * iz2; s = w0 + w1 + w2
            yield tt, (xmin[tt] + xx).astype(np.int64), (ymin[tt] + yy).astype(np.int64), w0 / s, w1 / s, w2 / s, 1.0 / s


LIGHT = np.array([-0.35, 0.45, -0.82]); LIGHT /= np.linalg.norm(LIGHT)


def render(scene, cam, W, H, bg=(238, 238, 242), textured=True, cull=True, use_alpha=True, stride=1):
    """-> (H,W,3) uint8. stride>1 draws every n-th triangle (fast preview while dragging).
    Opaque meshes use a z-buffer; meshes with an alpha mask (hair / beard cards) are blended softly, far to near, over the opaque image."""
    R = cam.matrix(); f = (H / 2) / math.tan(math.radians(cam.fov / 2)); campos = cam.world_position()
    op = ([], [], []); tr = ([], [], [], [])
    for m in scene:
        if not m.visible or not len(m.tris): continue
        tris = m.tris[::stride] if stride > 1 else m.tris
        q = np.stack([m.pos[:, 0] - cam.target[0], -(m.pos[:, 1] - cam.target[1]), m.pos[:, 2] - cam.target[2]], 1)
        pc = q @ R.T; pc[:, 2] += cam.dist
        if cull:                                               # draw only the triangles the game would draw: its winding decides which side is the front
            p0, p1, p2 = m.pos[tris[:, 0]], m.pos[tris[:, 1]], m.pos[tris[:, 2]]
            cr = np.cross(p1 - p0, p2 - p0); to = campos - (p0 + p1 + p2) / 3
            tris = tris[(cr * to).sum(1) * m.winding > 0]
        z = pc[tris, 2]; keep = (z > NEAR).all(1); tris, z = tris[keep], z[keep]
        if not len(tris): continue
        S = np.stack([W / 2 + f * pc[tris, 0] / z, H / 2 - f * pc[tris, 1] / z], 2)
        nc = np.stack([m.nrm[:, 0], -m.nrm[:, 1], m.nrm[:, 2]], 1) @ R.T
        tex = m.tex if textured else None
        for ti, px, py, l0, l1, l2, depth in _coverage(S, z, W, H):
            vt = tris[ti]; soft = None
            if tex is not None or m.alpha is not None:
                uv = l0[:, None] * m.uv[vt[:, 0]] + l1[:, None] * m.uv[vt[:, 1]] + l2[:, None] * m.uv[vt[:, 2]]
                u = np.mod(uv[:, 0], 1.0); v = np.mod(uv[:, 1], 1.0)
            if use_alpha and m.alpha is not None:
                ah, aw = m.alpha.shape; al = m.alpha[np.minimum((v * ah).astype(np.int64), ah - 1), np.minimum((u * aw).astype(np.int64), aw - 1)]
                sel = al > 0.05
                if not sel.any(): continue
                ti, px, py, l0, l1, l2, depth, vt, u, v, al = (a[sel] for a in (ti, px, py, l0, l1, l2, depth, vt, u, v, al))
                soft = np.clip((al - 0.12) / 0.5, 0.0, 1.0).astype(np.float32)
            if m.vcol is not None and textured:
                col = l0[:, None] * m.vcol[vt[:, 0]] + l1[:, None] * m.vcol[vt[:, 1]] + l2[:, None] * m.vcol[vt[:, 2]]
            elif tex is not None:
                th, tw = tex.shape[:2]; col = tex[np.minimum((v * th).astype(np.int64), th - 1), np.minimum((u * tw).astype(np.int64), tw - 1)].astype(np.float32)
            else:
                col = np.broadcast_to(np.array(m.color, np.float32), (len(ti), 3))
            n = l0[:, None] * nc[vt[:, 0]] + l1[:, None] * nc[vt[:, 1]] + l2[:, None] * nc[vt[:, 2]]
            n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
            shade = 0.32 + 0.68 * np.abs(n @ LIGHT)
            rgb = np.clip(col * shade[:, None], 0, 255).astype(np.uint8); pix = (py * W + px).astype(np.int64); dz = depth.astype(np.float32)
            if soft is None: op[0].append(pix); op[1].append(dz); op[2].append(rgb)
            else: tr[0].append(pix); tr[1].append(dz); tr[2].append(rgb); tr[3].append(soft)
    img = np.empty((H * W, 3), np.float32); img[:] = bg; zbuf = np.full(H * W, np.inf, np.float32)
    if op[0]:
        pix = np.concatenate(op[0]); zz = np.concatenate(op[1]); rgb = np.concatenate(op[2])
        order = np.argsort(-zz, kind='stable')                 # far first, so the nearest sample is written last
        img[pix[order]] = rgb[order]; zbuf[pix[order]] = zz[order]
    if tr[0]:
        pix = np.concatenate(tr[0]); zz = np.concatenate(tr[1]); rgb = np.concatenate(tr[2]).astype(np.float32); al = np.concatenate(tr[3])
        vis = zz < zbuf[pix]                                   # only what is in front of the opaque surfaces
        pix, zz, rgb, al = pix[vis], zz[vis], rgb[vis], al[vis]
        if len(pix):
            order = np.lexsort((-zz, pix)); pix, rgb, al = pix[order], rgb[order], al[order]      # per pixel: far -> near
            first = np.r_[True, pix[1:] != pix[:-1]]; idx = np.arange(len(pix)); rank = idx - np.maximum.accumulate(np.where(first, idx, 0))
            for r in range(int(min(rank.max(), 15)) + 1):
                sel = rank == r; p = pix[sel]; a = al[sel][:, None]
                img[p] = img[p] * (1 - a) + rgb[sel] * a
    return np.clip(img, 0, 255).astype(np.uint8).reshape(H, W, 3)


def snapshot(scene, path, W=900, H=900, yaw=0.0, pitch=0.0, zoom=1.0, **kw):
    cam = Camera(); cam.fit(scene); cam.yaw = math.radians(yaw); cam.pitch = math.radians(pitch); cam.dist /= zoom
    Image.fromarray(render(scene, cam, W, H, **kw)).save(path)


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Render a snapshot of a 2K19 pack or a 2K26 mod')
    ap.add_argument('--pack'); ap.add_argument('--mod'); ap.add_argument('--out', default='view.png')
    ap.add_argument('--yaw', type=float, default=0); ap.add_argument('--pitch', type=float, default=0)
    ap.add_argument('--zoom', type=float, default=1.0); ap.add_argument('--size', type=int, default=900); ap.add_argument('--nocull', action='store_true')
    a = ap.parse_args()
    if a.pack: sc = scene_from_pack(a.pack)
    else:
        import engine; sc = scene_from_mod(engine.ModSource(a.mod))
    snapshot(sc, a.out, a.size, a.size, a.yaw, a.pitch, a.zoom, cull=not a.nocull)
    print('wrote', a.out)
