"""Animated hair for 2K14: the game swings the hair with its own spring simulation when the hair model carries chains of hair bones
(kami_b00 ... kami_b08, each with a few child bones, all under Bip Head), the hair vertices are skinned to those bones, and the pack holds
member 60 (SpringHairSetting) and member 61 (SpringHairCollision: capsules on the body the hair must stay out of).
This module adds those chains (taken from a 2K14 pack with animated hair, see hairdonor.py) to a hair model, skins ported hair cards to them
by position along the nearest chain, and puts members 60 / 61 into the pack."""
import base64, struct, re
import numpy as np
from jboy19 import world_mats
from hairdonor import DONOR

PAL_MAX = 20
BASE_BONES = ['null', 'Bip', 'Bip Spine', 'Bip Spine1', 'Bip Neck', 'Neck_x', 'Bip Head']
SWING = 0.5               # most of the swing that is passed on: the rest stays on the head bone (1.0 = the full spring motion; the full motion stretched the cards into spikes)
HEAD_FADE = 2.0            # along a chain: the first bone's worth of hair stays on the head bone, fully on the chain from here on (in bone segments)


def _U(x, o): return struct.unpack_from('>I', x, o)[0]


def extend(xh, mh):
    """hair model bytes + parsed model with the donor hair-bone chains added -> (x2, m2, world positions, head index, chains) or None"""
    names = [b['name'] for b in mh['bones']]
    if names != BASE_BONES: return None
    bp = _U(xh, 40) + 8; old = bytes(xh[bp:bp + 80 * 7]); new = base64.b64decode(DONOR['raw'])
    x2 = bytearray(xh)
    while len(x2) % 16: x2.append(0)
    at = len(x2); x2 += old + new
    struct.pack_into('>I', x2, 40, at - 8)
    bones = list(mh['bones']) + [dict(name=n, T=t, E=e, parent=p) for n, t, e, p in zip(DONOR['names'], DONOR['T'], DONOR['E'], DONOR['parent'])]
    m2 = dict(mh); m2['bones'] = bones; m2['nbones'] = len(bones)
    W = world_mats(bones); pos = np.array([w[3, :3] for w in W])
    chains = {}
    for i, b in enumerate(bones):
        mt = re.match(r'kami_b(\d+)', b['name'])
        if mt: chains.setdefault(int(mt.group(1)), []).append(i)
    return bytes(x2), m2, pos, 6, [chains[k] for k in sorted(chains)]


def extend_cloth(xh, mh, anchors, root=2):
    """like extend(), but the 60 spring bones are re-placed to hang from bone `root` (Bip Spine) as cloth chains: anchors = [(top point, length)] one per chain
    (chain k hangs straight down from its top point over `length`).  -> (x2, m2, world positions, root, chains) or None"""
    import struct as _s
    names = [b['name'] for b in mh['bones']]
    if names != BASE_BONES: return None
    bp = _U(xh, 40) + 8; old = bytes(xh[bp:bp + 80 * 7]); raw = bytearray(base64.b64decode(DONOR['raw']))
    bones = list(mh['bones']); W = world_mats(bones)
    chain_of = [int(re.match(r'kami_b(\d+)', n).group(1)) for n in DONOR['names']]
    members = {}
    for j, c in enumerate(chain_of): members.setdefault(c, []).append(j)
    for c, js in members.items():
        top, length = anchors[c % len(anchors)]; top = np.asarray(top, float); n = len(js)
        pts = [top + np.array([0, length * k / max(n - 1, 1), 0]) for k in range(n)]           # +y is down in the model
        for k, j in enumerate(js):
            par = root if k == 0 else 7 + js[k - 1]
            Pw = W[par]; T = (pts[k] - Pw[3, :3]) @ np.linalg.inv(Pw[:3, :3])
            rec = raw[j * 80:(j + 1) * 80]
            _s.pack_into('>3f', rec, 16, *[float(v) for v in T]); _s.pack_into('>3f', rec, 32, 0.0, 0.0, 0.0); _s.pack_into('>i', rec, 48, par)
            tip = pts[k + 1] if k + 1 < n else pts[k] + (pts[k] - pts[k - 1] if k else np.array([0, 1.0, 0]))
            if k: _s.pack_into('>3f', rec, 64, *[float(v) for v in tip])
            raw[j * 80:(j + 1) * 80] = rec
            M = np.eye(4); M[3, :3] = T; W.append(M @ Pw)
            bones.append(dict(name=DONOR['names'][j], T=[float(v) for v in T], E=[0.0, 0.0, 0.0], parent=par))
    x2 = bytearray(xh)
    while len(x2) % 16: x2.append(0)
    at = len(x2); x2 += old + bytes(raw)
    _s.pack_into('>I', x2, 40, at - 8)
    m2 = dict(mh); m2['bones'] = bones; m2['nbones'] = len(bones)
    pos = np.array([w[3, :3] for w in W]); chains = {}
    for i, b in enumerate(bones):
        mt = re.match(r'kami_b(\d+)', b['name'])
        if mt: chains.setdefault(int(mt.group(1)), []).append(i)
    return bytes(x2), m2, pos, root, [chains[k] for k in sorted(chains)]


def _along(P, cp):
    """distance of every point to a chain polyline and the position along it (0 = first bone, len-1 = last bone)"""
    A = cp[:-1]; B = cp[1:]; AB = B - A; L2 = np.maximum((AB * AB).sum(1), 1e-9)
    t = np.clip(((P[:, None, :] - A[None]) * AB[None]).sum(2) / L2[None], 0, 1)
    Q = A[None] + t[:, :, None] * AB[None]; d = np.linalg.norm(P[:, None, :] - Q, axis=2)
    k = d.argmin(1); r = np.arange(len(P))
    return d[r, k], k + t[r, k]


def skin(P, N, UV, TR, static, pos, head, chains, freedom=None):
    """cut the hair into one mesh per group of chains (a mesh may use 20 bones) and skin it. static = vertices that must stay on the head (beard, eyebrows).
    -> list of dict(pos, nrm, uv, tris, palette, si, wt)"""
    groups, cur, n = [], [], 1
    for c in chains:
        if cur and n + len(c) > PAL_MAX: groups.append(cur); cur, n = [], 1
        cur.append(c); n += len(c)
    if cur: groups.append(cur)
    # every connected hair card / strand follows ONE chain (the one nearest its centre), so a card is never sheared between two chains
    import engine
    nc, lab = engine._components(P, TR)
    flat = [(g, c) for g, ch in enumerate(groups) for c in ch]
    cen = np.zeros((nc, 3)); cnt = np.zeros(nc)
    tri_c = lab
    for k in range(3):
        np.add.at(cen, tri_c, P[TR[:, k]]); np.add.at(cnt, tri_c, 1)
    cen /= np.maximum(cnt, 1)[:, None]
    dd = np.stack([_along(cen, pos[c])[0] for _, c in flat], 1); pick = dd.argmin(1)
    tg = np.array([flat[k][0] for k in pick])[tri_c]
    comp_chain = pick; out = []
    vert_comp = np.zeros(len(P), int); vert_comp[TR.ravel()] = np.repeat(tri_c, 3)
    for g, ch in enumerate(groups):
        ti = TR[tg == g]
        if len(ti) == 0: continue
        used, inv = np.unique(ti, return_inverse=True); tri = inv.reshape(-1, 3)
        Pg = P[used]; stat = static[used]
        pal = [head] + [b for c in ch for b in c]; loc = {b: k for k, b in enumerate(pal)}
        bs = np.zeros(len(Pg)); bc = np.zeros(len(Pg), int)
        vc = comp_chain[vert_comp[used]]
        for k, c in enumerate(ch):
            idx = [i for i, (gg, cc) in enumerate(flat) if gg == g and cc is c][0]; m = vc == idx
            if m.any(): _, s_ = _along(Pg[m], pos[c]); bs[m] = s_; bc[m] = k
        si = np.zeros((len(Pg), 4), int); wt = np.zeros((len(Pg), 4))      # unused slots point at bone 0 with weight 0 (an index like -1 would read a garbage matrix: 0 * NaN = NaN)
        h = np.clip(1.0 - (bs - 0.15) / (HEAD_FADE - 0.15), 0, 1); h = h * h * (3 - 2 * h)
        if freedom is not None:                                                   # from the mod's own .ycl: 0 = pinned to the head, 1 = swings freely
            fr_ = np.clip(freedom[used], 0, 1); hy = 1.0 - fr_ * fr_ * (3 - 2 * fr_)
            # only near the root: further down the strand the head weight must keep falling to zero, or a tip half on the head and half on the swinging chain is stretched into a spike
            h = np.maximum(h, hy * np.clip(1.0 - (bs - 1.0) / 2.0, 0, 1))
        h[stat] = 1.0
        j0 = np.floor(bs).astype(int); fr = bs - j0
        for v in range(len(Pg)):
            c = ch[bc[v]]; a = min(j0[v], len(c) - 1); b = min(a + 1, len(c) - 1)
            si[v, 0] = 0; wt[v, 0] = h[v]
            if h[v] < 0.999:
                wa = (1 - h[v]) * (1 - fr[v]) if a != b else (1 - h[v]); wb = (1 - h[v]) * fr[v] if a != b else 0.0
                si[v, 1] = loc[c[a]]; wt[v, 1] = wa * SWING
                if wb > 0: si[v, 2] = loc[c[b]]; wt[v, 2] = wb * SWING
                wt[v, 0] = 1.0 - wt[v, 1] - wt[v, 2]
        out.append(dict(pos=Pg, nrm=N[used], uv=UV[used], tris=tri, palette=pal, si=si, wt=wt))
    return out


def skin_smooth(P, N, UV, TR, static, pos, head, chains, freedom=None, rep=3, k=3, body=None, body_bone=None):
    """one mesh, one palette: head + ONE bone per chain (the one `rep` bones down). Every vertex blends the bones of its k nearest chains by distance, so neighbouring
    hair cards move together (no gaps / stripes between cards); how far it follows them grows from the scalp to the tip (monotonic, so no card is ever half on the head and
    half on a swinging bone)."""
    reps = [c[min(rep, len(c) - 1)] for c in chains]; pal = [head] + reps
    D = np.zeros((len(P), len(chains))); T = np.zeros_like(D)
    for i, c in enumerate(chains):
        d, s = _along(P, pos[c]); D[:, i] = d; T[:, i] = s / max(len(c) - 1, 1)
    k = min(k, len(chains)); nn = np.argsort(D, axis=1)[:, :k]; r = np.arange(len(P))[:, None]
    w = 1.0 / (D[r, nn] + 3.0) ** 2; w /= w.sum(1, keepdims=True)
    t = (w * T[r, nn]).sum(1)                                                  # depth along the strand: 0 at the scalp, 1 at the chain end (and beyond)
    x = np.clip((t - 0.08) / 0.55, 0, 1); h = 1.0 - x * x * (3 - 2 * x)
    if freedom is not None:                                                    # the mod's own .ycl: pinned near the root only
        fr_ = np.clip(freedom, 0, 1); hy = 1.0 - fr_ * fr_ * (3 - 2 * fr_); h = np.maximum(h, hy * np.clip(1.0 - t / 0.5, 0, 1))
    h[static] = 1.0
    si = np.zeros((len(P), 4), int); wt = np.zeros((len(P), 4))
    if body is not None and body_bone is not None:                             # hair lying on the shoulders / chest: rests on the spine bone and is not thrown around by the hair simulation
        k = min(k, 2); nn = nn[:, :k]; w = w[:, :k] / w[:, :k].sum(1, keepdims=True)
        pal = pal + [body_bone]; bw = np.clip(body, 0, 1); bw[static] = 0
        wt[:, 1:1 + k] = ((1.0 - h) * (1.0 - bw))[:, None] * SWING * w; si[:, 1:1 + k] = nn + 1
        wt[:, 3] = bw; si[:, 3] = len(pal) - 1
        wt[:, 0] = 1.0 - wt[:, 1:].sum(1)
        return _split_static(dict(pos=P, nrm=N, uv=UV, tris=TR, palette=pal, si=si, wt=wt), static)
    wt[:, 1:1 + k] = (1.0 - h)[:, None] * SWING * w; si[:, 1:1 + k] = nn + 1
    wt[:, 0] = 1.0 - wt[:, 1:].sum(1)
    return _split_static(dict(pos=P, nrm=N, uv=UV, tris=TR, palette=pal, si=si, wt=wt), static)


def _split_static(q, static):
    """beard / eyebrows go into their own mesh (head bone only); the hair keeps its own mesh and palette"""
    TR = np.asarray(q['tris']); st = np.asarray(static, bool)
    if not st.any() or st.all(): return [q]
    tri_st = st[TR].all(1)
    if not tri_st.any() or tri_st.all(): return [q]
    out = []
    for sel, hair in ((~tri_st, True), (tri_st, False)):
        T = TR[sel]; used = np.unique(T); remap = -np.ones(len(q['pos']), int); remap[used] = np.arange(len(used))
        si = q['si'][used]; wt = q['wt'][used]
        if hair: pal = q['palette']
        else: pal = [q['palette'][0]]; si = np.zeros_like(si); wt = np.zeros_like(wt); wt[:, 0] = 1.0
        out.append(dict(pos=q['pos'][used], nrm=q['nrm'][used], uv=q['uv'][used], tris=remap[T], palette=pal, si=si, wt=wt))
    return out


COLL_SCALE = 1.0          # body-collision capsule radius multiplier (hair stays off the body)


def collision_text():
    """SpringHairCollision rows: bone, n1, p1(xyz), n2, p2(xyz), radius. Radii are enlarged and torso capsules are added on both sides (front/back) so long hair stays over the body"""
    if COLL_SCALE == 1.0: return base64.b64decode(DONOR['m61'])      # exactly the donor's file
    out = []
    for ln in base64.b64decode(DONOR['m61']).decode('latin1').splitlines():
        f = ln.split('\t')
        if len(f) == 10:
            f[9] = '%g' % (float(f[9]) * COLL_SCALE)
            out.append('\t'.join(f))
        else:
            out.append(ln)
    r = 5 * COLL_SCALE
    extra = [('Bip Spine1', 12, 11, 0, 10.6, 12, -11, 0, 10.6, r),
             ('Bip Spine1', 12, 11, 0, 4, 12, -11, 0, 4, r),
             ('Bip Spine1', 5, 6, -5, 15, 5, -6, -5, 15, r),
             ('Bip Spine1', 5, 6, 5, 6, 5, -6, 5, 6, r),
             ('Bip Spine1', 5, 6, -5, 6, 5, -6, -5, 6, r),
             ('Bip Spine', 12, 9, 0, 6, 12, -9, 0, 6, r),
             ('Bip Spine', 5, 5, 5, 6, 5, -5, 5, 6, r),
             ('Bip Spine', 5, 5, -5, 6, 5, -5, -5, 6, r)]
    return ('\n'.join(out) + '\n').encode('latin1')


def add_members(sec):
    """put SpringHairSetting (60) and SpringHairCollision (61) into a pack section (existing ones are replaced); the PACH header grows by 12 bytes per new member"""
    new = {60: base64.b64decode(DONOR['m60']), 61: collision_text()}
    mem = sec['mem']
    for k, data in new.items():
        hit = [m for m in mem if m['id'] == k]
        if hit: hit[0]['data'] = data; hit[0]['blob'] = None; continue
        mem.append(dict(id=k, data=data, orig=None, blob=None))
    first, rest = mem[0], sorted(mem[1:], key=lambda m: m['id'])
    mem[:] = [first] + rest
    hdr = bytearray(sec['hdr']); want = 0x14 + 12 * (len(mem) - 1)
    if len(hdr) < want: hdr += b'\0' * (want - len(hdr))
    struct.pack_into('<I', hdr, 4, len(mem)); sec['hdr'] = bytes(hdr)
