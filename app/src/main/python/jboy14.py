"""WWE 2K14 (Xbox 360) JBOY helpers: raw mesh access, palette handling, writer.
Differences from 2K19 (jboy19_write):  header is 0x48 bytes, no shape-name table, no global bone palette.
Every mesh record instead carries its OWN skin palette: w[2] = count (max 20), w[3..22] = bone index + 1 (0xffffffff = unused);
per-vertex weight slots (8 bytes: [slot,0,0,0][float weight]) index into that palette."""
import struct, numpy as np, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from jboy19 import U, F, nm, read_jboy
from jboy19_write import pof_encode, name16, raw_mesh
from strips import stripify

PRIM = 0x06000000
PAL_MAX = 20
UNUSED = 0xffffffff


def palette_of(me):
    n = me['w'][2]
    return [me['w'][3 + k] - 1 for k in range(n)]


def mesh_geometry(x, m, i):
    """-> pos, file-normals, uv, tris(stored orientation), bone(n,slots) (skeleton index, -1 empty), wt(n,slots)"""
    import viewer_core as VC
    p = m['meshes'][i]; w = p['w']; n = p['n']; slots = p['slots']
    vb = np.frombuffer(x, dtype='>f4', count=7 * n, offset=U(x, w[26] + 8) + 8).reshape(n, 7)
    pos = vb[:, :3].astype(float); nrm = vb[:, 3:6].astype(float)
    uv = np.frombuffer(x, dtype='>f4', count=2 * n, offset=w[28] + 8).reshape(n, 2).astype(float)
    raw = np.frombuffer(x, dtype='u1', count=8 * n * slots, offset=w[27] + 8).reshape(n, slots, 8)
    idx = raw[:, :, 0].astype(int); wt = np.ascontiguousarray(raw[:, :, 4:8]).view('>f4').reshape(n, slots).astype(float)
    pal = np.array([w[3 + k] - 1 if w[3 + k] != UNUSED else -1 for k in range(PAL_MAX)] + [-1])
    bone = np.where(idx < PAL_MAX, pal[np.minimum(idx, PAL_MAX)], -1)
    wt = np.where(bone >= 0, wt, 0)
    return pos, nrm, uv, VC.strip_tris(x, p), bone, wt


def tangents(pos, uv, tris):
    t = np.zeros_like(pos); p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    u0, u1, u2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    e1, e2 = p1 - p0, p2 - p0; d1, d2 = u1 - u0, u2 - u0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; r = np.where(abs(r) < 1e-12, 1e-12, r)
    tt = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    for k in range(3): np.add.at(t, tris[:, k], tt)
    n = np.linalg.norm(t, axis=1, keepdims=True)
    return np.where(n > 1e-9, t / np.maximum(n, 1e-9), np.array([1., 0, 0]))


def sphere(pos):
    c = (pos.min(0) + pos.max(0)) / 2; r = float(np.linalg.norm(pos - c, axis=1).max())
    return c, r


def _i(f): return struct.unpack('>I', struct.pack('>f', float(f)))[0]


def make_mesh14(tpl, pos, nrm_file, uv, tris, palette, slot_idx, wts, overrides=None, tang=None):
    """New mesh record on a template raw_mesh (same shader/params/flags).
    palette: list of skeleton bone indices (<=20); slot_idx (n,slots) indexes palette (-1 = none); wts (n,slots)."""
    n = len(pos); slots = slot_idx.shape[1]; w = list(tpl['w'])
    assert len(palette) <= PAL_MAX and n <= 65535
    vb = np.zeros((n, 28), 'u1'); vb[:, :24] = np.concatenate([pos, nrm_file], 1).astype('>f4').view('u1').reshape(n, 24)
    vb[:, 24:28] = 255
    rec = np.zeros((n, slots, 8), 'u1'); rec[:, :, 0] = np.where(slot_idx >= 0, slot_idx, 255)
    ww = np.where(slot_idx >= 0, wts, 0).astype('>f4'); rec[:, :, 4:8] = np.ascontiguousarray(ww).view('u1').reshape(n, slots, 4)
    w[2] = len(palette)
    for k in range(PAL_MAX): w[3 + k] = palette[k] + 1 if k < len(palette) else UNUSED
    c, r = sphere(pos); w[42], w[43], w[44], w[45] = _i(c[0]), _i(c[1]), _i(c[2]), _i(r * 1.02 + 0.01)
    ov = overrides or {}
    params = [(nm_, t, struct.pack('>I', ov[nm_]) if nm_ in ov else v) for nm_, t, v in tpl['params']]
    tb = tang if tang is not None else tangents(pos, uv, tris)
    return dict(w=w, n=n, slots=slots, blocks=[vb.tobytes()], wb=rec.tobytes(), ub=uv.astype('>f4').tobytes(),
                tb=tb.astype('>f4').tobytes(), strips=[(PRIM, stripify(tris))], params=params)


def hidden_mesh14(tpl):
    pos = np.zeros((3, 3)) + np.array([0, -90., 0]); nrm = np.tile([0, 0, 1.], (3, 1))
    return make_mesh14(tpl, pos, nrm, np.zeros((3, 2)), np.array([[0, 1, 2]]), [3], np.zeros((3, 1), int), np.ones((3, 1)), tang=np.zeros((3, 3)))


def build14(m, x, meshes):
    """Write a 2K14 JBOY: header(0x48) | mesh records | per-mesh data | bones | tex names | groups, then POF0. Bones/tex/groups copied from template."""
    o = bytearray(m['bas']); ptrs = []; B = 8
    def put32(at, v): struct.pack_into('>I', o, at, v & 0xffffffff)
    def ptr(at, target): put32(at, target - B); ptrs.append(at - B)
    nm_ = len(meshes); descAt = len(o); o += b'\0' * (184 * nm_)
    for i, me in enumerate(meshes):
        w = list(me['w']); n = me['n']; slots = me['slots']; nb = len(me['blocks'])
        vl = len(o); o += b'\0' * (4 * nb); vds = []
        for blk in me['blocks']: vds.append(len(o)); o += blk
        wd = len(o); o += me['wb']; ud = len(o); o += me['ub']; td = len(o); o += me['tb']
        ih = len(o); o += b'\0' * (12 * len(me['strips'])); ids = []
        for _, idx in me['strips']: ids.append(len(o)); o += np.asarray(idx, dtype='>u2').tobytes()
        while len(o) % 4: o.append(0)
        pl = len(o); o += b'\0' * (4 * len(me['params'])); pat = []
        for name, typ, val in me['params']:
            pat.append(len(o)); o += name16(name) + struct.pack('>HH', typ, 20 + len(val)) + val
        for k, vd in enumerate(vds): ptr(vl + 4 * k, vd)
        for k, (prim, idx) in enumerate(me['strips']):
            put32(ih + 12 * k, prim if prim > 255 else prim << 24); put32(ih + 12 * k + 4, len(idx)); ptr(ih + 12 * k + 8, ids[k])
        for k, a in enumerate(pat): ptr(pl + 4 * k, a)
        w[0] = n; w[1] = len(me['strips']); w[23] = slots; w[25] = nb; w[37] = len(me['params']); w[40] = n
        d = descAt + 184 * i
        for k in range(46): put32(d + 4 * k, w[k])
        ptr(d + 4 * 26, vl); ptr(d + 4 * 27, wd); ptr(d + 4 * 28, ud); ptr(d + 4 * 29, td); ptr(d + 4 * 38, pl); ptr(d + 4 * 39, ih)
    while (len(o) - B) % 16: o.append(0)
    nb_ = m['nbones']; boneAt = len(o); bp = U(x, 40) + 8; o += x[bp:bp + 80 * nb_]
    texAt = len(o)
    for t in m['tex']: o += name16(t)
    ntex = len(m['tex'])
    grpAt = len(o); gp = U(x, 48) + 8; ng = U(x, 52); o += x[gp:gp + 32 * ng]
    hdr = bytearray(x[:m['bas']]); o[:m['bas']] = hdr
    put32(24, nm_); ptr(28, descAt); put32(32, nb_); put32(36, ntex)
    ptr(40, boneAt); ptr(44, texAt); ptr(48, grpAt); put32(52, ng)
    ln = len(o) - 8; o[0:4] = b'JBOY'; put32(4, ln); put32(12, ln)
    pof = pof_encode(ptrs)
    return bytes(o) + b'POF0' + struct.pack('>I', len(pof)) + pof
