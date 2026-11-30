"""WWE 2K26 mod -> WWE 2K14 (Xbox 360) character pack, on a 2K14 base pack.
usage: python port14.py <base.pac> <2k26 mod folder> <out.pac> [--no-gear]"""
import os, sys, io, re, struct, glob, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import engine, textures as TX
from jboy19 import read_jboy, world_mats
from jboy14 import *
from pac14 import read_pac, write_pac
from viewer14 import parse_tex_container, decode_dds
from scipy.spatial import cKDTree

LOG = print
GEAR_SPEC = {'cloth': dict(g_fSpecLev=0.9, g_fSpecPow=20.0, g_fSSLevel=0.0, g_fSpecLvBase=0.5, g_fSpecPwBase=8.0),
             'leather': dict(g_fSpecLev=2.2, g_fSpecPow=60.0, g_fSSLevel=0.0, g_fSpecLvBase=1.2, g_fSpecPwBase=20.0)}


def fl(v): return struct.unpack('>I', struct.pack('>f', v))[0]


# ======================================================================== skeleton mapping 2K26 -> 2K14 Bip
def bone_map_2k26(bones26, bip):
    """index map for every 2K26 bone -> 2K14 skeleton index (explicit joints, everything else follows its nearest mapped ancestor)"""
    ix = {b['name']: i for i, b in enumerate(bip)}
    E = {'J_Hips': 'Bip Pelvis', 'J_Spine1': 'Bip Spine', 'J_Chest': 'Bip Spine1', 'J_Neck': 'Bip Neck', 'J_Head': 'Bip Head',
         'J_Jaw': 'd_kuchi', 'J_lowerTeeth': 'd_kuchi', 'J_upperTeeth': 'Bip Head', 'J_Eye_L': 'l_eye', 'J_Eye_R': 'r_eye'}
    for s, S in (('L', 'L'), ('R', 'R')):
        E.update({'J_Clavicle_%s' % s: 'Bip %s Clavicle' % S, 'J_Shoulder_%s' % s: 'Bip %s UpperArm' % S, 'J_Elbow_%s' % s: 'Bip %s Forearm' % S,
                  'J_Wrist_%s' % s: 'Bip %s Hand' % S, 'J_Leg_%s' % s: 'Bip %s Thigh' % S, 'J_Knee_%s' % s: 'Bip %s Calf' % S,
                  'J_Foot_%s' % s: 'Bip %s Foot' % S, 'J_Toe_%s' % s: 'Bip %s Toe0' % S})
        # fingers: 2K26 F1/F2/F3 -> Bip Finger n / n1 / n2 ; metacarpal F0 -> hand.  Bip: 0 thumb 1 index 2 middle 3 ring 4 pinky
        for fn, bn in (('Index', 1), ('Middle', 2), ('Ring', 3), ('Pinky', 4)):
            E['J_%sF0_%s' % (fn, s)] = 'Bip %s Hand' % S
            for k, suf in ((1, ''), (2, '1'), (3, '2')): E['J_%sF%d_%s' % (fn, k, s)] = 'Bip %s Finger%d%s' % (S, bn, suf)
        for k, suf in ((1, '0'), (2, '01'), (3, '02')): E['J_ThumbF%d_%s' % (k, s)] = 'Bip %s Finger%s' % (S, suf)
    mp = np.full(len(bones26), ix['Bip Pelvis'], int); direct = np.zeros(len(bones26), bool)
    for i, b in enumerate(bones26):
        j = i
        while j >= 0 and bones26[j]['name'] not in E: j = bones26[j]['parent']
        if j >= 0:
            mp[i] = ix[E[bones26[j]['name']]]; direct[i] = (j == i)
        elif b['name'].startswith(('H_', 'S_')) is False and False: pass
    return mp, direct


# ======================================================================== source meshes
_RT = {}
def rig_for(mc, bip):
    k = id(mc)
    if k not in _RT:
        mp, direct = bone_map_2k26(mc.bones, bip); _RT[k] = (mp, Retarget(mc.bones, bip, mp, direct))
    return _RT[k]


EYE_SHIFT = np.array([0.0, -0.35, 0.0])   # extra offset for the fitted eyeballs (cm)
MAX_TRIS_BY_MATERIAL = {'tights': 8000}   # legwear is a skin-tight copy of the legs: cheap to decimate
MAX_TRIS = 25000          # a single 2K26 mesh above this is welded + decimated (2K14 draws far fewer triangles than 2K26)


def src_geometry(sm, bip, tops=4, wmin=0.03, max_tris=None, log=None, follow=None):
    """pos (retargeted to the 2K14 rest pose), file-normals, uv, stored-orientation tris, top-4 weights on 2K14 bones"""
    engine._LOG = lambda *a: None
    pos, nrm, uv, tri = engine.src_arrays(sm)
    mc, k = sm.mcd, sm.k; mb = mc.meshes[k]; mp, rt = rig_for(mc, bip)
    sb = mb['sb'].astype(int); sw = mb['sw'].astype(float)
    limit = (MAX_TRIS_BY_MATERIAL.get(sm.key.lower().replace('m_', '', 1), MAX_TRIS)) if max_tris is None else max_tris
    if len(tri) > limit:                                          # weld duplicated vertices, then quadric-decimate
        from decimate import decimate
        keys = np.concatenate([np.round(pos * 1000), np.round(uv * 1000)], 1)
        _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True); inv = np.asarray(inv).reshape(-1)
        nn = np.zeros((len(first), 3)); np.add.at(nn, inv, nrm); nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9)
        pos, nrm, uv, sb, sw = pos[first], nn, uv[first], sb[first], sw[first]; tri = inv[tri]
        n0 = len(tri); tri = decimate(pos, tri, limit)
        used = np.unique(tri); remap = np.full(len(pos), -1); remap[used] = np.arange(len(used))
        pos, nrm, uv, sb, sw = pos[used], nrm[used], uv[used], sb[used], sw[used]; tri = remap[tri]
        (log or print)('  %s: %d tris reduced to %d (welded + decimated, %d verts)' % (sm.key, n0, len(tri), len(pos)))
    if follow is not None:                                        # head attachment (mask): move with the head mesh's own retarget displacement, so it stays glued to the face
        from scipy.spatial import cKDTree
        hs, hn = follow; d, ix = cKDTree(hs).query(pos, k=6); w = 1.0 / (d + 0.3); w /= w.sum(1, keepdims=True)
        pos = pos + (((hn - hs)[ix]) * w[..., None]).sum(1)
    else: pos = rt(pos, sb, sw)
    ob = np.zeros((len(pos), tops), int); ow = np.zeros((len(pos), tops))
    for v in range(len(pos)):
        d = {}
        for b, w in zip(sb[v], sw[v]):
            if w > 0: d[mp[b]] = d.get(mp[b], 0) + w
        it = sorted(d.items(), key=lambda t: -t[1])[:tops]
        s = sum(w for _, w in it) or 1.0
        it = [(b, w / s) for b, w in it]
        it = [(b, w) for b, w in it if w >= wmin] or it[:1]
        s = sum(w for _, w in it)
        for j, (b, w) in enumerate(it): ob[v, j] = b; ow[v, j] = w / s
    return pos, -nrm, uv, tri, ob, ow


class Retarget:
    """Move meshes from the 2K26 rest pose into the 2K14 rest pose. Every skinned joint pair (2K26 joint -> 2K14 joint) gives a displacement;
    a vertex follows the displacement of the bones that skin it, interpolated along each bone segment so limbs stretch smoothly."""
    def __init__(self, bones26, bip, mp, direct):
        W26 = world_mats(bones26); Wb = world_mats(bip)
        self.P = np.array([w[3, :3] for w in W26]); Pb = np.array([w[3, :3] for w in Wb])
        n = len(bones26); self.D = np.zeros((n, 3)); self.anc = np.arange(n); self.end = np.full(n, -1)
        for i in range(n):
            j = i
            while not direct[j] and bones26[j]['parent'] >= 0: j = bones26[j]['parent']
            self.anc[i] = j if direct[j] else i
        for i in range(n):
            if direct[i]: self.D[i] = Pb[mp[i]] - self.P[i]
        kids = {}
        for i, b in enumerate(bones26):
            if b['parent'] >= 0: kids.setdefault(b['parent'], []).append(i)
        def first_direct(i):
            for c in kids.get(i, []):
                if 'stub' in bones26[c]['name']: continue
                if direct[c]: return c
                r = first_direct(c)
                if r is not None: return r
            return None
        PREF = {'J_Wrist_L': 'J_MiddleF1_L', 'J_Wrist_R': 'J_MiddleF1_R'}
        names = {b['name']: i for i, b in enumerate(bones26)}
        for i in range(n):
            if direct[i]:
                nm_ = bones26[i]['name']
                e = names.get(PREF.get(nm_, ''), None) if nm_ in PREF else first_direct(i)
                if e is not None and np.linalg.norm(self.P[e] - self.P[i]) > 1e-3: self.end[i] = e
    def __call__(self, pos, sb, sw):
        d = np.zeros_like(pos)
        for b in np.unique(sb[sw > 0]):
            a = self.anc[b]; m = (sb == b) & (sw > 0)
            rows, cols = np.nonzero(m); w = sw[rows, cols]
            if self.end[a] < 0: dv = np.tile(self.D[a], (len(rows), 1))
            else:
                e = self.end[a]; ax = self.P[e] - self.P[a]; t = np.clip(((pos[rows] - self.P[a]) @ ax) / (ax @ ax), 0, 1)[:, None]
                dv = (1 - t) * self.D[a] + t * self.D[e]
            np.add.at(d, rows, w[:, None] * dv)
        tot = sw.sum(1, keepdims=True); d = d / np.maximum(tot, 1e-9)
        return pos + d


# ======================================================================== palette splitting
def split_parts(ob, ow, tris, limit=PAL_MAX):
    """cut a mesh into parts whose skin palette has <= limit bones; returns list of triangle index arrays"""
    used = [set(int(b) for b, w in zip(ob[v], ow[v]) if w > 0) for v in range(len(ob))]
    prim = ob[np.arange(len(ob)), np.argmax(ow, 1)]
    tb = [used[a] | used[b] | used[c] for a, b, c in tris]
    key = np.lexsort((tris.min(1), prim[tris[:, 0]]))      # group by the first vertex's dominant bone
    parts = []; cur = []; S = set()
    for t in key:
        u = tb[t]
        if len(S | u) > limit:
            parts.append(np.array(cur)); cur = []; S = set()
        cur.append(t); S |= u
    if cur: parts.append(np.array(cur))
    return parts


def extract_part(pos, nrm, uv, tris, ob, ow, tsel, max_v=65000):
    t = tris[tsel]; used = np.unique(t); remap = np.full(len(pos), -1); remap[used] = np.arange(len(used))
    pal = sorted(set(int(b) for b, w in zip(ob[used].ravel(), ow[used].ravel()) if w > 0))
    slot = {b: i for i, b in enumerate(pal)}
    si = np.full((len(used), ob.shape[1]), -1); wt = np.zeros((len(used), ob.shape[1]))
    for j, v in enumerate(used):
        for s in range(ob.shape[1]):
            if ow[v, s] > 0: si[j, s] = slot[int(ob[v, s])]; wt[j, s] = ow[v, s]
    return pos[used], nrm[used], uv[used], remap[t], pal, si, wt


# ======================================================================== textures
TILES = {   # name: (x, y, w, h) in the 2048x1024 atlas
    'head': (0, 0, 512, 512), 'body': (512, 0, 1024, 512), 'jacket': (0, 512, 512, 512), 'trunks': (512, 512, 512, 512),
    'shoes': (1024, 512, 512, 256), 'kneepads': (1024, 768, 256, 256), 'red': (1280, 768, 256, 256), 'red2': (1536, 768, 256, 256),
    'tape': (1792, 768, 128, 128), 'mask': (1536, 512, 512, 256)}
TILES_CODY = dict(TILES)
TILES_WIDE = {   # layout for mods with many small clothing pieces (2K25): the base's own gear is dropped anyway, so the lower half of the atlas is free
    'head': (0, 0, 512, 512), 'body': (512, 0, 1024, 512), 'mask1': (0, 512, 512, 512), 'mask': (512, 512, 512, 512),
    'outfit': (1024, 512, 512, 256), 'jacket': (1536, 512, 512, 256), 'shoes': (1024, 768, 256, 256), 'jacket1': (1280, 768, 256, 256),
    'l_kneepad': (1536, 768, 256, 256), 'star': (1792, 768, 256, 128), 'starthing': (1792, 896, 128, 128),
    'l_wrist': (1920, 896, 64, 32), 'r_wrist': (1920, 928, 64, 32), 'straps': (1984, 896, 64, 64), 'mask_back': (1920, 960, 64, 64), 'r_kneepad': (1984, 960, 64, 64)}
ATLAS = (2048, 1024)


def choose_layout(ms):
    TILES.clear(); keys = {s.key.lower().replace('m_', '', 1) for s in ms.meshes}
    TILES.update(TILES_WIDE if keys & {'outfit', 'mask1', 'starthing', 'l_kneepad'} else TILES_CODY)


def load_img(path, size=None):
    im = TX.decode(open(path, 'rb').read())
    if size and im.size != size: im = im.resize(size, Image.LANCZOS)
    return im


def tex_for(sm, kinds):
    p = engine.find_texture(sm, kinds)
    return p


def build_container(entries):
    """2K14 texture container: u32 n, 0x100, 0, 0x10 | n x (name[16], 'dds\\0', size, offset, 0) | 16-aligned DDS blobs"""
    n = len(entries); o = bytearray(0x10 + 32 * n); struct.pack_into('<IIII', o, 0, n, 0x100, 0, 0x10)
    off = len(o); offs = []
    for name, dds in entries:
        offs.append(off); off += len(dds); off = (off + 15) & ~15
    body = bytearray()
    for (name, dds), of in zip(entries, offs):
        body += b'\0' * (of - len(o) - len(body)); body += dds
    for i, ((name, dds), of) in enumerate(zip(entries, offs)):
        e = 0x10 + 32 * i; o[e:e + 16] = name.encode()[:15].ljust(16, b'\0'); o[e + 16:e + 20] = b'dds\0'; struct.pack_into('<III', o, e + 20, len(dds), of, 0)
    out = bytes(o) + bytes(body); return out + b'\0' * ((-len(out)) % 16)


# ======================================================================== the port
ROLE_TILE = {'head': 'head', 'body': 'body'}
def tile_of(sm):
    if sm.role in ROLE_TILE: return ROLE_TILE[sm.role]
    m = sm.key.lower(); m = m[2:] if m.startswith('m_') else m
    if 'outfit' not in TILES: m = {'tights': 'trunks', 'pants': 'trunks', 'trousers': 'trunks'}.get(m, m)            # long legwear shares the legwear tile
    return m if m in TILES else None


def paste_tile(canvas, img, tile, mode='RGBA'):
    x, y, w, h = tile
    canvas.paste(img.resize((w, h), Image.LANCZOS).convert(mode), (x, y))


def _dilate(m, k):
    try:
        import cv2; return cv2.dilate(m, np.ones((k, k), 'u1'))
    except ImportError:
        from scipy.ndimage import binary_dilation
        return binary_dilation(m > 0, np.ones((k, k), bool)).astype('u1')


def _inpaint(img, m):
    try:
        import cv2; return cv2.inpaint(img, m * 255, 7, cv2.INPAINT_TELEA)
    except ImportError:
        from scipy.ndimage import distance_transform_edt, gaussian_filter
        idx = distance_transform_edt(m > 0, return_distances=False, return_indices=True)
        f = img[idx[0], idx[1]].astype(float)
        for c in range(3): f[..., c] = gaussian_filter(f[..., c], 4)
        return np.where((m > 0)[..., None], f, img).astype('u1')

def fix_skin(col, cody_col):
    """Fill black (covered-by-clothing) holes in the body skin tile and grade skin towards 2K14's warmer tone."""
    a = np.asarray(col.convert('RGB')).copy(); c = np.asarray(cody_col.convert('RGB')).astype(float)
    def skinmask(img, box):
        x0, y0, x1, y1 = box; r = img[y0:y1, x0:x1].astype(float)
        return (r.sum(2) > 240) & (r[..., 0] > r[..., 2] + 20)
    # 1) holes: dark pixels in the body tile outside tattoo boxes
    x0, y0, x1, y1 = 512, 0, 1536, 512
    body = a[y0:y1, x0:x1]; lum = body.astype(float).sum(2)
    dark = np.zeros(lum.shape, 'u1')
    for (ya, yb, xa, xb) in ((196, 240, 580, 1024),):                    # clothing-covered islands (underarm / back)
        dark[ya:yb, xa:xb] = (lum[ya:yb, xa:xb] < 260)
    dark = _dilate(dark, 9)
    inp = _inpaint(body, dark); a[y0:y1, x0:x1] = inp
    # 2) tone: match mean skin colour (head & body) to Cody's, +saturation
    for box in ((0, 0, 512, 512), (512, 0, 1536, 512)):
        sx0, sy0, sx1, sy1 = box; m_f = skinmask(a, box); m_c = skinmask(c, box)
        if m_f.sum() < 500 or m_c.sum() < 500: continue
        mf = a[sy0:sy1, sx0:sx1][m_f].astype(float).mean(0); mc = c[sy0:sy1, sx0:sx1][m_c].mean(0)
        gain = np.clip(mc / mf, 0.85, 1.4) * np.array([0.84, 0.76, 0.70])        # darker, tanner than Cody's raw mean: 2K14 shader brightens skin
        reg = a[sy0:sy1, sx0:sx1].astype(float); lum = reg.mean(2, keepdims=True)
        sk = skinmask(a, box)[..., None]
        out = reg * gain; out = lum * gain.mean() + (out - lum * gain.mean()) * 1.2
        a[sy0:sy1, sx0:sx1] = np.where(sk, np.clip(out, 0, 255), reg).astype('u1')
    return Image.fromarray(a, 'RGB')


def _set_positions(me, pos):
    """replace vertex positions of a raw mesh record (28-byte vertices) and refresh its culling sphere"""
    from jboy14 import sphere, _i
    n = me['n']; vb = np.frombuffer(me['blocks'][0], 'u1').reshape(n, 28).copy()
    vb[:, :12] = np.ascontiguousarray(np.asarray(pos, '>f4')).view('u1').reshape(n, 12)
    me = dict(me); me['blocks'] = [vb.tobytes()]; w = list(me['w']); c, r = sphere(np.asarray(pos, float))
    w[42], w[43], w[44], w[45] = _i(c[0]), _i(c[1]), _i(c[2]), _i(r * 1.02 + 0.01); me['w'] = w
    return me



def tuck_under(pos, MP, MN, log=print, reach=None, depth=1.2, ymax=None):
    """head vertices lying outside a mask's cloth (nose, brow, cheeks) are pulled just beneath its surface"""
    from scipy.spatial import cKDTree
    c = MP.mean(0); n = MN / (np.linalg.norm(MN, axis=1, keepdims=True) + 1e-9)
    n = np.where(((MP - c) * n).sum(1, keepdims=True) < 0, -n, n)                       # outward-facing normals
    if reach is None: reach = 0.08 * np.ptp(MP, axis=0).max()
    T = cKDTree(MP); d, i = T.query(pos, k=1); s = ((pos - MP[i]) * n[i]).sum(1)
    # only vertices that sit along the cloth's normal (tangential offset small) count as 'poking through'; verts beside an opening (mouth, eyes) stay
    dk, ik = T.query(pos, k=10); cen = MP[ik].mean(1); off = pos - cen; off = off - (off * n[i]).sum(1, keepdims=True) * n[i]
    enclosed = np.linalg.norm(off, axis=1) < 0.7 * dk.mean(1)                      # cloth on all sides of the vertex, not beside an opening (mouth / eyes)
    above = np.ones(len(pos), bool) if ymax is None else pos[:, 1] < ymax                # leave the mouth area (lips) alone
    mv = enclosed & above & (d < reach) & (s > -depth) & (np.abs(s) >= 0.75 * d) & (s < 5.0)
    disp = np.zeros_like(pos); disp[mv] = -n[i][mv] * np.clip(s[mv] + depth, 0, 3.0)[:, None]
    r = 0.04 * np.ptp(MP, axis=0).max(); H = cKDTree(pos[mv]); dd, jj = H.query(pos, k=1)        # fade the push out over the neighbouring vertices so the skin does not tear
    near = (~mv) & (dd < r); disp[near] = disp[mv][jj[near]] * (1 - dd[near] / r)[:, None]
    out = pos + disp
    log('  head: %d vertices tucked under the mask' % mv.sum()); tuck_under.moved = mv; return out


def eye_targets(head_pos, eye_pos):
    """The eyelid slits of the ported head are found as the densest horizontal band of vertices below each eyeball; every eyeball is moved so that it sits
    in its slit (retargeting moves the eye mesh and the head by different amounts, which buries the eyeballs inside the head)."""
    out = np.zeros(3); res = []
    for sgn in (1, -1):
        e = eye_pos[eye_pos[:, 0] * sgn > 0]; c = e.mean(0)
        win = head_pos[(abs(head_pos[:, 0] - c[0]) < 3.2) & (head_pos[:, 1] > c[1] - 1) & (head_pos[:, 1] < c[1] + 9) & (head_pos[:, 2] < c[2] - 0.5)]
        if len(win) < 20: return None
        ys = np.arange(c[1] - 1, c[1] + 9, 0.25); cnt = [(abs(win[:, 1] - y) < 0.4).sum() for y in ys]; y0 = ys[int(np.argmax(cnt))]
        band = win[abs(win[:, 1] - y0) < 0.5]
        target = np.array([(band[:, 0].min() + band[:, 0].max()) / 2, y0, band[:, 2].mean() - 0.3 + 1.2])          # eyeball front just proud of the lid plane (eye mesh is 2.4 cm deep)
        res.append((sgn, target - c))
    return res



def list_meshes(mod_folder):
    """[(material, role, triangles)] of every mesh of a 2K26 mod that the porter can place in a 2K14 pack"""
    ms = engine.ModSource(mod_folder, log=lambda *a: None); choose_layout(ms)
    return [(s.key, s.role, int(s.tris)) for s in ms.meshes if s.role in USE_DEFAULT and s.tris > 0 and tile_of(s)]


USE_DEFAULT = ('head', 'body', 'gear_body', 'gear_bottoms', 'gear_shoes', 'gear_knee', 'gear_wrist')


def run(base_path, mod_folder, out_path, use=USE_DEFAULT, log=print, select=None):
    d = open(base_path, 'rb').read(); secs = read_pac(d); sec = secs[0]
    mem = {m['id']: m for m in sec['mem']}; main = sec['mem'][0]; x = main['data']; m = read_jboy(x)
    bip = m['bones']; raw = [raw_mesh(x, m, i) for i in range(m['count'])]
    tpl_body, tpl_head = raw[1], raw[5]
    ms = engine.ModSource(mod_folder, log=lambda *a: None); choose_layout(ms)
    sel = [s for s in ms.meshes if s.role in use and s.tris > 0 and tile_of(s) and (select is None or s.key in select)]
    if not sel: raise SystemExit('no meshes selected for this pack')
    log('selected 2K26 meshes: ' + ', '.join('%s[%s]' % (s.key, s.role) for s in sel))

    # ---- textures: atlas ---------------------------------------------------------------------------------
    texd = {}
    for i in (0xa, 0xc):
        b = mem[i]['data']
        for name, off, size in parse_tex_container(b): texd[name] = b[off:off + size]
    cody_col = decode_dds(texd['color']); cody_nrm = decode_dds(texd['normal']); cody_msk = decode_dds(texd['Mask'])
    col = cody_col.copy()                                                           # untouched regions (eyes, teeth, mouth) keep Cody's pixels
    nrm = Image.merge('RGBA', [c.resize(ATLAS, Image.BILINEAR) for c in cody_nrm.convert('RGBA').split()])
    msk = cody_msk.convert('RGB').resize(ATLAS, Image.BILINEAR).convert('RGBA')
    cx = lambda r: (int(r[0] * 2048), int(r[1] * 1024), int(r[2] * 2048), int(r[3] * 1024))
    analog = {'head': (0, 0, 512, 512), 'body': (512, 0, 1536, 512)}              # Cody regions whose mask/normal values fit the new tile
    legs = (512, 512, 1024, 1024)
    done = set()
    for s in sel:
        t = tile_of(s)
        if t in done: continue
        done.add(t); T = TILES[t]
        cp = engine.find_texture(s, engine.COLOR_KINDS); npth = engine.find_texture(s, engine.NORMAL_KINDS)
        if cp: paste_tile(col, TX.decode(open(cp, 'rb').read()).convert('RGB'), T, 'RGBA')
        else: log('  no colour texture for %s' % s.key)
        if npth:
            raw_n = TX.decode(open(npth, 'rb').read()); rgba = np.asarray(raw_n.convert('RGBA')).copy()
            a = np.asarray(Image.fromarray(np.ascontiguousarray(rgba[..., :3]), 'RGB').resize((T[2], T[3]), Image.LANCZOS).convert('RGBA')).copy()      # RGB only: resizing RGBA premultiplies by a zero alpha and wipes the normal
            if rgba[..., 3].std() > 20: a[..., 3] = np.asarray(Image.fromarray(rgba[..., 3]).resize((T[2], T[3]), Image.LANCZOS))     # DXT5nm: x lives in alpha
            chans = {'RG': (a[..., 0], a[..., 1]), 'AG': (a[..., 3], a[..., 1]), 'RA': (a[..., 0], a[..., 3])}      # plain / DXT5nm / other swizzles
            def _score(c): return abs(float(c[0].mean()) - 128) + abs(float(c[1].mean()) - 128) + float(c[0].std() + c[1].std()) * 0.5
            best = min(chans, key=lambda k: _score(chans[k]))
            if _score(chans[best]) > 90: best = None                                          # not a usable tangent normal map (e.g. black / wrong format)
            if best is None:
                log('  %s: normal map unusable, using a flat normal' % os.path.basename(npth)); nrm.paste((128, 128, 255, 10 if t in ('head', 'body') else 16), (T[0], T[1], T[0] + T[2], T[1] + T[3]))
            else:
                if best != 'RG': log('  %s: normal map stored as %s, converted' % (os.path.basename(npth), best))
                cx_, cy_ = chans[best]
                xy = np.stack([cx_, cy_], -1).astype(float) / 255 * 2 - 1; z = np.sqrt(np.clip(1 - (xy ** 2).sum(-1), 0, 1))
                out = np.zeros(a.shape, 'u1'); out[..., 0] = cx_; out[..., 1] = cy_; out[..., 2] = np.clip((z * 0.5 + 0.5) * 255, 0, 255); out[..., 3] = 10 if t in ('head', 'body') else 16
                nrm.paste(Image.fromarray(out, 'RGBA'), (T[0], T[1]))
        else: nrm.paste((128, 128, 255, 16), (T[0], T[1], T[0] + T[2], T[1] + T[3]))
        src = analog.get(t, legs); msk.paste(msk.crop(src).resize((T[2], T[3]), Image.BILINEAR), (T[0], T[1]))
        log('  tile %-9s <- %s' % (t, os.path.basename(cp or '-')))
    if any(s.role in ('head', 'body') for s in sel): col = fix_skin(col, cody_col)     # attire-only mods leave the base's own skin alone
    col = col.convert('RGBA')
    col_dds = TX.encode_mips(col.convert('RGBA'), 'DXT1')
    # the base's own 512x512 normal / mask stay untouched; only the tiles we replaced are written back (RGB and alpha resized separately:
    # resizing RGBA premultiplies by the (low) alpha and destroys the normal map, which is what made the eyes and skin look wrong)
    nrm_small = cody_nrm.convert('RGBA').copy(); msk_small = cody_msk.convert('RGB').copy()
    for t in done:
        X, Y, W, H = TILES[t]; box = (X // 4, Y // 2, (X + W) // 4, (Y + H) // 2); sz = (box[2] - box[0], box[3] - box[1])
        tn = nrm.crop((X, Y, X + W, Y + H)); rgb = tn.convert('RGB').resize(sz, Image.BOX); al = tn.split()[3].resize(sz, Image.BOX)
        rgb.putalpha(al); nrm_small.paste(rgb, box[:2])
        msk_small.paste(msk.convert('RGB').crop((X, Y, X + W, Y + H)).resize(sz, Image.BOX), box[:2])
    nrm_dds = TX.encode_mips(nrm_small, 'DXT5'); msk_dds = TX.encode_mips(msk_small, 'DXT1')
    pass

    # ---- meshes ------------------------------------------------------------------------------------------
    new = []
    keep = [0, 9, 13, 14]                                                             # eye, mouth bag, teeth (their UVs stay in the untouched part of the atlas)
    if not any(s.role in ('head', 'body') for s in sel):                              # attire-only mod: keep every mesh of the base pack, add the gear
        keep = list(range(len(raw))); log('attire-only mod: keeping all base meshes')
    fit = {}
    if any(s.role == 'head' for s in sel):                                              # fit the base's eyes / mouth parts to the new head
        for role, bi in (('eyes', 0), ('mouthbag', 9)):
            ss = [t for t in ms.meshes if t.role == role and t.tris > 0]
            if not ss: continue
            bp = mesh_geometry(x, m, bi)[0]
            gps = [src_geometry(t, bip, log=log)[0] for t in ss]; gp = np.concatenate(gps) if role == 'eyes' else gps[0]
            if len(gp) == len(bp) or role == 'eyes':
                if role == 'eyes':
                    hp = [src_geometry(t, bip, log=log)[0] for t in ms.meshes if t.role == 'head' and t.tris > 0]
                    hp = [max(hp, key=len)] if hp else []
                    tg = eye_targets(hp[0], gp) if hp else None
                    gp = gp.copy()
                    if tg:
                        for sgn, dv in tg: gp[gp[:, 0] * sgn > 0] += dv
                        log('  eyes moved into the eyelid slits: shifts ' + ', '.join('(%.1f %.1f %.1f)' % tuple(dv) for _, dv in tg))
                    if len(gp) != len(bp) or len(ss) > 1:                                                # 2K25 eyes are other meshes: keep the base eyeballs, move each to the new eye position
                        q = bp.copy()
                        for sgn in (1, -1):
                            a_, b_ = gp[gp[:, 0] * sgn > 0], q[q[:, 0] * sgn > 0]
                            if len(a_) and len(b_): q[q[:, 0] * sgn > 0] += a_.mean(0) - b_.mean(0)
                        gp = q
                    fit[bi] = gp + EYE_SHIFT
                else: fit[bi] = bp + (gp - bp).mean(0)
                if role == 'mouthbag':
                    for bj in (13, 14):                                                   # teeth / tongue follow the mouth bag
                        fit[bj] = mesh_geometry(x, m, bj)[0] + (gp - bp).mean(0)
                log('  fitted %s to the new head (shift %.2f)' % (role, np.linalg.norm((gp - bp).mean(0))))
    for i in keep: new.append(_set_positions(raw[i], fit[i]) if i in fit else raw[i])
    stats = []
    follow = None
    hs_ = [t for t in sel if t.role == 'head']
    if hs_:
        hsrc = engine.src_arrays(hs_[0])[0]; hnew = src_geometry(hs_[0], bip, log=log)[0]
        if len(hsrc) == len(hnew): follow = (hsrc, hnew)
    TK = [src_geometry(s, bip, log=log) for s in sel if s.role == 'gear_bottoms']
    if TK:
        from scipy.spatial import cKDTree as _KD
        TP = np.concatenate([g[0] for g in TK]); TT = _KD(TP); T_Y0 = TP[:, 1].min() + 2.0                # tights top edge (y is negative-up)
    JK = [src_geometry(s, bip, log=log) for s in sel if s.role == 'gear_body' and 'jacket' in s.key.lower()]
    if JK:
        from scipy.spatial import cKDTree
        JP = np.concatenate([g[0] for g in JK]); JN = np.concatenate([-g[1] for g in JK]); JT = cKDTree(JP)
    MKY = None
    _mb = [t for t in ms.meshes if t.role == 'mouthbag' and t.tris > 0]
    if _mb: MKY = float(src_geometry(_mb[0], bip, log=lambda *a: None)[0][:, 1].min())            # top of the mouth bag (y is negative-up)
    MKP = MKN = None                                                                  # worn masks: the head must stay under them (the retarget moves nose / brow through the cloth)
    mk = [src_geometry(s, bip, log=log, follow=follow) for s in sel if 'mask' in s.key.lower() and s.role == 'gear_body']
    if mk and hs_:
        MKP = np.concatenate([g[0] for g in mk]); MKN = np.concatenate([g[1] for g in mk])
    for s in sel:
        T = TILES[tile_of(s)]
        pos, nrm_f, uv, tris, ob, ow = src_geometry(s, bip, log=log, follow=(follow if (follow is not None and 'mask' in s.key.lower()) else None))
        if MKP is not None and s.role == 'head': pos = tuck_under(pos, MKP, MKN, log, ymax=MKY)
        if TK and s.role == 'body':                                                   # skin under tight legwear would poke through it
            dt_, _ = TT.query(pos); bur = (dt_ < 2.0) & (pos[:, 1] > T_Y0)
            kt = ~bur[tris].all(1); log('  body: removed %d triangles under the tights' % (~kt).sum()); tris = tris[kt]
        if JK and s.role == 'body':                                                   # drop skin triangles buried under the jacket (they poke through it when animated)
            dj, ij = JT.query(pos); sdj = ((pos - JP[ij]) * JN[ij]).sum(1)
            buried = (dj < 1.0) & (sdj < 0.0)
            keep_t = ~buried[tris].all(1); log('  body: removed %d buried triangles' % (~keep_t).sum()); tris = tris[keep_t]
        uv2 = np.stack([(T[0] + uv[:, 0] * T[2]) / ATLAS[0], (T[1] + uv[:, 1] * T[3]) / ATLAS[1]], 1)
        tpl = tpl_head if s.role == 'head' else tpl_body
        ov = {}
        if s.role.startswith('gear'):
            feel = 'leather' if s.role in ('gear_shoes', 'gear_knee') else 'cloth'
            ov = {k: fl(v) for k, v in GEAR_SPEC[feel].items()}
        parts = split_parts(ob, ow, tris)
        for pi, tsel in enumerate(parts):
            P, N, UV, TR, pal, si, wt = extract_part(pos, nrm_f, uv2, tris, ob, ow, tsel)
            if len(P) > 65000: raise SystemExit('part too large')
            new.append(make_mesh14(tpl, P, N, UV, TR, pal, si, wt, overrides=ov))
        stats.append((s.key, len(pos), len(tris), len(parts)))
        log('  %-14s %5d verts %5d tris -> %d mesh parts (palette <= %d bones)' % (s.key, len(pos), len(tris), len(parts), PAL_MAX))
    y = build14(m, x, new)
    main['data'] = y
    # hair model: hidden (hair conversion not done yet)
    for mid, mm in mem.items():
        if mid == 0x2710:
            xh = mm['data']; mh = read_jboy(xh); rh = [raw_mesh(xh, mh, i) for i in range(mh['count'])]
            mm['data'] = build14(mh, xh, [hidden_mesh14(rh[0])])
    # texture containers
    def rebuild(mid, repl):
        b = mem[mid]['data']; ents = []
        for name, off, size in parse_tex_container(b): ents.append((name, repl.get(name, b[off:off + size])))
        mem[mid]['data'] = build_container(ents)
    rebuild(0xc, {'color': col_dds}); rebuild(0xa, {'normal': nrm_dds, 'Mask': msk_dds})
    out = write_pac(d, secs)
    open(out_path, 'wb').write(out)
    log('wrote %s  (%d bytes; base was %d)' % (out_path, len(out), len(d)))
    return stats


MAIN_BUDGET = 3000000          # bytes of the decoded main model; packs with a 3.20 MB model load, a 3.57 MB one crashed


def run_fit(base_path, mod_folder, out_path, budget=None, log=print, select=None):
    """run() repeated with smaller triangle limits on clothing meshes until the main model fits the size budget (head and body keep their detail)"""
    global MAX_TRIS_BY_MATERIAL
    budget = MAIN_BUDGET if budget is None else budget
    ms = engine.ModSource(mod_folder, log=lambda *a: None); role = {s.key: s.role for s in ms.meshes}
    saved = dict(MAX_TRIS_BY_MATERIAL); lim = {}
    try:
        for attempt in range(5):
            MAX_TRIS_BY_MATERIAL = dict(saved); MAX_TRIS_BY_MATERIAL.update({k.lower().replace('m_', '', 1): v for k, v in lim.items()})
            stats = run(base_path, mod_folder, out_path, log=log, select=select)
            size = len(read_pac(open(out_path, 'rb').read())[0]['mem'][0]['data'])
            log('main model %.2f MB (budget %.2f MB)' % (size / 1e6, budget / 1e6))
            if size <= budget: return stats
            gear = [(m, v, t) for m, v, t, p in stats if not role.get(m, '').startswith(('head', 'body'))]
            g = sum(v * 80 + t * 2.2 for _, v, t in gear)
            if not gear or g <= 0: break
            f = max(0.2, (budget - (size - g)) / g) * 0.96
            for m, v, t in gear: lim[m] = max(2500, int(t * f))
            log('  over budget: clothing triangle limits -> ' + ', '.join('%s %d' % kv for kv in lim.items()))
        log('WARNING: could not fit the size budget; the game may crash')
        return stats
    finally: MAX_TRIS_BY_MATERIAL = saved


if __name__ == '__main__':
    base, mod, out = sys.argv[1:4]
    run(base, mod, out)
