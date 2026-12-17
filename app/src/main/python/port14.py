"""WWE 2K26 mod -> WWE 2K14 (Xbox 360) character pack, on a 2K14 base pack.
usage: python port14.py <base.pac> <2k26 mod folder> <out.pac> [--no-gear]"""
import os, sys, io, re, struct, glob, copy
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import engine, textures as TX, hairphys
from jboy19 import read_jboy, world_mats
from jboy14 import *
from pac14 import read_pac, write_pac
from viewer14 import parse_tex_container, decode_dds
from scipy.spatial import cKDTree

LOG = print
GEAR_SPEC = {'cloth': dict(g_fSpecLev=0.9, g_fSpecPow=20.0, g_fSSLevel=0.0, g_fSpecLvBase=0.5, g_fSpecPwBase=8.0),
             'leather': dict(g_fSpecLev=2.2, g_fSpecPow=60.0, g_fSSLevel=0.0, g_fSpecLvBase=1.2, g_fSpecPwBase=20.0)}

SKIN_SPEC = dict(g_fSpecLev=1.6, g_fSpecPow=70.0, g_fSpecLvBase=0.9)      # Cody's skin is oily (5.0 / 100 / 3.0): that is the 'shiny model'; a 2K26 skin is mostly matte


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
    k = (id(mc), id(bip))
    if k not in _RT or _RT[k][0] is not mc or _RT[k][1] is not bip:      # keep references: a freed object's id() can be reused by the next skeleton
        mp, direct = bone_map_2k26(mc.bones, bip); _RT[k] = (mc, bip, mp, Retarget(mc.bones, bip, mp, direct))
    return _RT[k][2], _RT[k][3]


EYE_SCALE = 0.78                                                                    # size of the base eyeballs relative to the base head when fitted into a mod head
EYE_SHIFT = np.array([0.0, -0.35, 0.0])   # extra offset for the fitted eyeballs (cm)
EYE_DY = 0.0      # experiment: vertical offset of the converted eyes (cm, +down)
EYE_ROLL = 0.0    # experiment: roll of each converted eye in degrees
EYE_PUSH = 0.62                                                                     # fraction of the 2K26 eye-to-lid gap that is kept (smaller = eyeball closer to the lid opening, no dark gap)
EYE_GROW = 1.02                                                                     # the converted eyeballs are enlarged a little so they fill the lid opening
EYE_GAP = 0.55     # cm the eye front sits behind the lid surface (smaller = further out of the socket)
MAX_TRIS_BY_MATERIAL = {'tights': 8000}   # legwear is a skin-tight copy of the legs: cheap to decimate
MAX_TRIS = 25000          # a single 2K26 mesh above this is welded + decimated (2K14 draws far fewer triangles than 2K26)


_DONOR = []                                                      # [body mesh] while a run is going (weight donor for attire files whose skeleton has no bone names)
_NAMED = {}


def _named_rig(mc, bip):
    k = id(mc)
    if k not in _NAMED: _NAMED[k] = (mc, int(sum(bone_map_2k26(mc.bones, bip)[1])) > 0)
    return _NAMED[k][1]


class _TooBig(Exception): pass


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
    if _DONOR and sm.kind == 'attire' and not _named_rig(mc, bip):   # an attire pack with an anonymous skeleton (bone_0000 ...): weights and retarget come from the nearest vertices of the body mesh
        from scipy.spatial import cKDTree
        bm = _DONOR[0]; hs = engine.src_arrays(bm)[0]
        _DONOR.clear()
        try: hn, _, _, _, bob, bow = src_geometry(bm, bip, log=lambda *a: None)
        finally: _DONOR.append(bm)
        d_, ix = cKDTree(hs).query(pos, k=6); w = 1.0 / (d_ + 0.3); w /= w.sum(1, keepdims=True)
        pos = pos + (((hn - hs)[ix]) * w[..., None]).sum(1)
        ob = bob[ix[:, 0]]; ow = bow[ix[:, 0]]
        return pos, -nrm, uv, tri, ob, ow
    if KEEP_SKELETON: pass                                        # alignment of the 2K26 skeleton kept as authored
    elif follow is not None:                                        # head attachment (mask): move with the head mesh's own retarget displacement, so it stays glued to the face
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


TURN_BONES = ('UpperArm', 'Forearm', 'Hand', 'Finger', 'Thigh', 'Calf', 'Foot', 'Toe', 'Clavicle', 'Spine', 'Neck')       # 'Bip Spine' also matches 'Bip Spine1'


def _rot_between(a, b):
    """minimal rotation matrix (applied to column vectors) taking unit vector a onto unit vector b"""
    v = np.cross(a, b); s = np.linalg.norm(v); c = float(a @ b)
    if s < 1e-9: return np.eye(3) if c > 0 else -np.eye(3)
    k = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    return np.eye(3) + k + k @ k * ((1 - c) / (s * s))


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
        # shape-preserving retarget: every skinned segment is turned (minimal rotation, twist kept) from its 2K26 direction onto its 2K14 direction and stretched along its axis
        # to the 2K14 bone length - girth and muscle shape of the mod stay as authored, the rig / rest pose is the 2K14 one
        self.Pb = np.array([Pb[mp[i]] for i in range(n)]); self.R = {}; self.u = {}; self.sc = {}; self.parent = [b['parent'] for b in bones26]
        for i in range(n):
            e = self.end[i]
            if not direct[i] or e < 0 or not any(t in bip[mp[i]]['name'] for t in TURN_BONES): continue   # pelvis / head keep the plain displacement (their 2K26 bones are stubs)
            u0 = self.P[e] - self.P[i]; l0 = np.linalg.norm(u0); u1 = self.Pb[e] - self.Pb[i]; l1 = np.linalg.norm(u1)
            if l0 < 1e-3 or l1 < 1e-3: continue
            u0 /= l0; u1 /= l1; self.R[i] = _rot_between(u0, u1); self.u[i] = (u0, u1); self.sc[i] = float(np.clip(l1 / l0, 0.7, 1.4))
    def __call__(self, pos, sb, sw):
        d = np.zeros_like(pos)
        for b in np.unique(sb[sw > 0]):
            a = self.anc[b]; m = (sb == b) & (sw > 0)
            rows, cols = np.nonzero(m); w = sw[rows, cols]
            if SHAPE_RETARGET:
                if a in self.R:                                               # segment: turn + stretch along the bone
                    u0, u1 = self.u[a]; v = pos[rows] - self.P[a]; al = (v @ u0)[:, None]; perp = v - al * u0
                    new = self.Pb[a] + al * self.sc[a] * u1 + perp @ self.R[a].T
                else:                                                         # leaf (head, hand tip ...): follow the rotation of the nearest turned ancestor
                    j = a; R = np.eye(3)
                    while j >= 0:
                        if j in self.R: R = self.R[j]; break
                        j = self.parent[j]
                    new = self.Pb[a] + (pos[rows] - self.P[a]) @ R.T
                np.add.at(d, rows, w[:, None] * (new - pos[rows])); continue
            if self.end[a] < 0: dv = np.tile(self.D[a], (len(rows), 1))
            else:
                e = self.end[a]; ax = self.P[e] - self.P[a]; t = np.clip(((pos[rows] - self.P[a]) @ ax) / (ax @ ax), 0, 1)[:, None]
                dv = (1 - t) * self.D[a] + t * self.D[e]
            np.add.at(d, rows, w[:, None] * dv)
        tot = sw.sum(1, keepdims=True); d = d / np.maximum(tot, 1e-9)
        return pos + d * RETARGET_STRENGTH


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


FACE_SNAP = 0.6                 # hair / beard cards closer than this to the face skin are laid flush on it
BEARD_DENSITY = 1.0             # (budget.json: stubble_density) share of the stubble cards kept
HAIR_BLEND = True                 # (budget.json: hair_blend) smooth blend between neighbouring hair chains (False = every card follows one chain)
HAIR_YCL = True                   # (budget.json: hair_from_ycl) read how far each hair vertex may swing from the mod's .ycl
CLOTH_PHYS = False            # (budget.json: cloth_physics) EXPERIMENTAL: the swinging part of a coat / jacket (picked from the .ycl) is moved into the hair model and hung on spring bones
CLOTH_FREE = 0.4              # (budget.json: cloth_free) a jacket vertex counts as swinging cloth when the .ycl lets it move this much (0..1)
CLOTH_KEYS = ('jacket', 'coat', 'cape', 'skirt', 'robe', 'cloak')
CLOTH_GEO = []
HAIR_REST = False           # hair lying on the shoulders / chest rides on the spine (stays resting on the body)
HAIR_PHYS = True                  # (budget.json: hair_physics) hair-bone chains + spring settings, so the hair swings in the game
HAIR_BODY_GAP = 0.5               # (budget.json: hair_body_gap) long hair is kept this far outside the body / clothes
HAIR_FOLLOW = True                # (budget.json: hair_follows_spine) the lower part of long hair follows the spine, so it does not slice through the back
HIDE_HANDS = False                # True = delete the bare hand under a cut-out glove (the user wants the fingers kept)
GLOVE_ALIGN = True
GLOVE_SHIFT = 0.0               # (budget.json: glove_shift) gloves / hand wraps are moved this far towards the fingertips; 0 = off
GLOVE_X0 = 56.0                 # clothing further out than this on the arm counts as glove
PART_VERT_LIMIT = 20000         # a mesh part above ~22000 vertices crashed the game in tests (Ryu: 24211) - bigger pieces are reduced
CUT_BIG_PIECES = False          # off: a piece over 65000 vertices is reduced instead of being cut into extra parts


def cap_parts(parts, tris, pos, cap=60000, log=None):
    """cut any part that has more than `cap` vertices into pieces (a mesh holds at most 65535): split along the tallest axis, recursively"""
    if not CUT_BIG_PIECES: return parts
    out = []
    def go(ts):
        if len(np.unique(tris[ts])) <= cap or len(ts) < 2: out.append(ts); return
        c = pos[tris[ts]].mean(1); ax = int(np.argmax(c.max(0) - c.min(0))); o = ts[np.argsort(c[:, ax])]; h = len(o) // 2
        go(o[:h]); go(o[h:])
    for ts in parts: go(np.asarray(ts))
    if log and len(out) > len(parts): log('  big piece cut into %d parts (each under 65000 vertices)' % len(out))
    return out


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
    odd = {k for k in {s.key.lower().replace('m_', '', 1) for s in ms.meshes if s.kind == 'attire' and s.role in USE_DEFAULT and s.tris > 0}} - set(TILES_CODY) - {'head', 'body', 'tops', 'tights', 'pants', 'trousers'}
    TILES.update(TILES_WIDE if (keys & {'outfit', 'mask1', 'starthing', 'l_kneepad'}) or odd else TILES_CODY)               # pieces the Cody layout has no tile for (underwear, wrist_r, kneepad_l ...) -> the roomier layout with a tile allocator
    if 'outfit' in TILES:                                                      # 2K25-style layout: give long tights / tops / sleeve pieces their own tile where the slot is not taken by a piece of this mod
        for name, rect, clash in (('tops', (0, 512, 512, 512), {'mask1'}), ('tights', (512, 512, 512, 512), {'mask'}),
                                  ('l_a_acce', (1280, 768, 256, 256), {'jacket1'}), ('r_a_acce', (1792, 768, 256, 128), {'star'})):
            if name in keys and not (keys & clash): TILES[name] = rect
    if 'outfit' in TILES and {'tights', 'mask'} <= keys and 'mask1' not in keys and TILES.get('mask') == (512, 512, 512, 512):      # a face mask AND long tights: the big square goes to the tights (they cover most of the screen), the mask takes the other one
        TILES['mask'] = (0, 512, 512, 512); TILES['tights'] = (512, 512, 512, 512); TILES.pop('mask1', None)
    # pieces this layout has no tile for (underwear, elbow pads ...): they get the atlas rectangles of tiles this mod does not use
    have = {s.key.lower().split('__')[0].replace('m_', '', 1) for s in ms.meshes if s.kind == 'attire' and s.role in USE_DEFAULT and s.tris > 0}
    extra = sorted([k for k in have if k not in TILES and k not in ('head', 'body')], key=lambda k: (not any(t in k for t in ('underwear', 'brief', 'trunk')), k))
    if extra and 'outfit' in TILES:
        used = [v for k_, v in TILES.items() if k_ in keys or k_ in ('tops', 'tights', 'l_a_acce', 'r_a_acce')]
        free = [TILES.pop(n) for n in ('mask1', 'mask', 'outfit', 'jacket1', 'l_kneepad', 'star', 'starthing') if n in TILES and n not in keys and TILES[n][2] * TILES[n][3] >= 128 * 128 and TILES[n] not in used]
        free.sort(key=lambda r: -r[2] * r[3])
        big = [k for k in extra if any(t in k for t in ('underwear', 'brief', 'trunk'))]; small = [k for k in extra if k not in big]
        for k in big:
            if free: TILES[k] = free.pop(0)                                    # the trunks keep a large rectangle
        cells = []
        for (x, y, w, h) in free:                                              # small pieces (elbow pads ...) share 256x256 cells, the rest stays free for hair / beard
            cw = min(w, 256); ch = min(h, 256); cells += [(x + i * cw, y + j * ch, cw, ch) for j in range(h // ch) for i in range(w // cw)]
        for k, r in zip(small, cells): TILES[k] = r
    if 'outfit' in TILES and 'shoes' in keys and 'outfit' not in keys and not any(v == TILES['outfit'] for k_, v in TILES.items() if k_ != 'outfit'):   # shoe textures are 2:1: use the wide 512x256 slot when nothing else took it
        TILES['shoes'] = TILES.pop('outfit')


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


# ------------------------------------------------------------------------------------------------ hair / beard cards
HAIR_SLOTS = [(0, 512, 512, 512), (512, 512, 512, 512), (1024, 512, 512, 256), (1536, 512, 512, 256), (1024, 768, 256, 256), (1280, 768, 256, 256)]
HAIR_COLOR = (66, 44, 32)
HAIR_GAIN = 2.0                                                                       # vertex paint brightness (the 2K26 engine exposes it ~2x): set hair_beard_brightness in budget.json
HAIR_FILL = 11                                                                       # card fill radius (texels at 2048): higher = denser / less see-through


def _overlap(a, b): return a[0] < b[0] + b[2] and b[0] < a[0] + a[2] and a[1] < b[1] + b[3] and b[1] < a[1] + a[3]


def hair_map_path(sm, suffix):
    stem = (getattr(sm, 'parent', None) or sm.key).lower(); stem = stem[2:] if stem.startswith('m_') else stem
    d = os.path.join(os.path.dirname(sm.path), 'Textures')
    for n in (stem, stem.rstrip('0123456789')):
        for ext in ('dds', 'png'):                                                        # (a 2K19 source writes its strand map as .png)
            f = os.path.join(d, '%s_%s.%s' % (n, suffix, ext))
            if os.path.isfile(f): return f
    return None


def hair_rgb_of(sm):
    """dye colour of a hair mesh from a 2K19 source (its colour map's mean), or None"""
    try:
        stem = (getattr(sm, 'parent', None) or sm.key).lower(); stem = stem[2:] if stem.startswith('m_') else stem
        f = os.path.join(os.path.dirname(sm.path), 'Textures', stem + '_rgb.txt')
        if os.path.isfile(f): return tuple(int(v) for v in open(f).read().split())
    except Exception: pass
    return None


def bake_vertex_color(sm, size, with_cover=False):
    """Rasterise the mesh's per-vertex colour paint (COLOR stream, linear) into its first UV set -> (h, w, 3) sRGB uint8 or None.  2K26 stores the hair / beard colour
    (root-to-tip gradient, highlights) as vertex paint, 2K14 has no vertex colour, so it is baked into the colour texture."""
    mc, k = sm.mcd, sm.k; col = mc.stream(k, 'COLOR')
    if col is None or len(col) == 0: return None
    pos, nrm, uv, tri = engine.src_arrays(sm); w, h = size
    c = np.clip(col[:, :3].astype(float) / 255.0 * HAIR_GAIN, 0, 1) ** (1 / 2.2) * 255.0                       # vertex paint is linear: encode to sRGB
    img = np.zeros((h, w, 3)); cov = np.zeros((h, w), bool)
    P = np.stack([np.clip(uv[:, 0], 0, 1) * (w - 1), np.clip(uv[:, 1], 0, 1) * (h - 1)], 1)
    for t in tri:
        a, b, d = P[t[0]], P[t[1]], P[t[2]]
        x0, x1 = int(np.floor(min(a[0], b[0], d[0]))), int(np.ceil(max(a[0], b[0], d[0]))); y0, y1 = int(np.floor(min(a[1], b[1], d[1]))), int(np.ceil(max(a[1], b[1], d[1])))
        den = (b[1] - d[1]) * (a[0] - d[0]) + (d[0] - b[0]) * (a[1] - d[1])
        if abs(den) < 1e-9: continue
        gx, gy = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
        l0 = ((b[1] - d[1]) * (gx - d[0]) + (d[0] - b[0]) * (gy - d[1])) / den; l1 = ((d[1] - a[1]) * (gx - d[0]) + (a[0] - d[0]) * (gy - d[1])) / den; l2 = 1 - l0 - l1
        m = (l0 >= -0.02) & (l1 >= -0.02) & (l2 >= -0.02) & (gx < w) & (gy < h)
        if not m.any(): continue
        img[gy[m], gx[m]] = l0[m, None] * c[t[0]] + l1[m, None] * c[t[1]] + l2[m, None] * c[t[2]]; cov[gy[m], gx[m]] = True
    if not cov.any(): return None
    cover = cov.copy()
    try:                                                                              # texels outside every UV island take the nearest painted colour (cards are filled out later)
        from scipy.ndimage import distance_transform_edt
        ix = distance_transform_edt(~cov, return_distances=False, return_indices=True); img = img[ix[0], ix[1]]
    except Exception:
        img[~cov] = img[cov].mean(0)
    out = np.clip(img, 0, 255).astype(np.uint8)
    return (out, cover) if with_cover else out


BEARD_BINS = 64
def beard_palette(sm):
    """beard cards: the vertex paint, smoothed over neighbouring vertices, as a 1-D colour ramp (-> (ramp (BEARD_BINS,3) uint8, per-vertex colour (n,3) float 0-255) or None)"""
    try:
        col = sm.mcd.stream(sm.k, 'COLOR')
        if col is None or len(col) == 0: return None
        from scipy.spatial import cKDTree
        pos = engine.src_arrays(sm)[0]
        if len(pos) != len(col): return None
        lin = np.clip(col[:, :3].astype(float) / 255.0 * HAIR_GAIN * 0.7, 0, 1)
        _, nb = cKDTree(pos).query(pos, k=min(10, len(pos)))
        sm_ = lin[nb].mean(1)
        c = sm_ ** (1 / 2.2) * 255.0
        order = np.argsort(c.sum(1)); q = order[np.linspace(0, len(order) - 1, BEARD_BINS).astype(int)]
        return np.clip(c[q], 0, 255).astype(np.uint8), c
    except Exception:
        return None


def _k19_colour(sm, G, size, log=print):
    """hair / beard cards from a 2K19 pack: the colour map written from the .pac, spread under the strand mask so every filled card pixel carries a real texel; None for other sources"""
    try:
        import src19
        if not src19.is_2k19_folder(os.path.dirname(os.path.dirname(sm.path))): return None
        cf = engine.find_texture(sm, engine.COLOR_KINDS)
        if not cf: return None
        from scipy.ndimage import distance_transform_edt
        ci_im = TX.decode(open(cf, 'rb').read()).convert('RGB'); wk = (min(ci_im.width, 512), min(ci_im.height, 512))      # (worked at <= 512 px: small and fast on a phone)
        ci = np.asarray(ci_im.resize(wk, Image.BOX)); del ci_im
        g = np.asarray(G.resize(wk, Image.BILINEAR)) > 40
        if g.any() and not g.all():
            idx = distance_transform_edt(~g, return_indices=True, return_distances=False); ci = ci[idx[0], idx[1]]
        log('  %s: colour taken from the pack texture %s' % (sm.key, os.path.basename(cf)))
        return np.asarray(Image.fromarray(np.ascontiguousarray(ci)).resize(size, Image.BOX))
    except Exception as ex:
        log('  %s: pack texture colour skipped (%s)' % (sm.key, ex)); return None


def hair_tile_image(sm, size, rgb, log=print):
    """colour + 1-bit strand alpha for a hair-card tile, from the 2K26 'rai' map (G = strand alpha, R = root-to-tip)"""
    from PIL import ImageFilter
    f = hair_map_path(sm, 'rai'); rgb = np.array(rgb, float)
    if f:
        rai = (Image.open(f) if f.lower().endswith('.png') else TX.decode(open(f, 'rb').read())).convert('RGBA'); R, G = rai.split()[0], rai.split()[1]
    else:                                                                              # no 'rai' map: many mods keep the strand cut-out in the colour map's ALPHA (hair_color.dds = black strands on alpha)
        G = None
        try:
            cf = engine.find_texture(sm, engine.COLOR_KINDS)
            if cf:
                ci = TX.decode(open(cf, 'rb').read()).convert('RGBA'); al = ci.split()[3]; an = np.asarray(al)
                if an.min() < 40 and 0.02 < (an > 128).mean() < 0.6: G = al; R = al; log('  %s: strand alpha taken from %s' % (sm.key, os.path.basename(cf)))
        except Exception: G = None
        if G is None:
            log('  %s: no hair map found, cards stay solid' % sm.key); return Image.new('RGBA', size, tuple(int(v) for v in rgb) + (255,))
    # 2K26 strands are 1-2 texels wide and sparse; 2K14 shows hair as alpha-tested cards.  Fill each card (large dilation, so it reads as solid hair, not see-through)
    # and keep the strand structure as colour streaks.
    A = G.filter(ImageFilter.MaxFilter(HAIR_FILL)).filter(ImageFilter.GaussianBlur(1.5)).resize(size, Image.BOX)
    a = (np.asarray(A) > 40).astype(np.uint8) * 255
    tex19 = _k19_colour(sm, G, size, log)
    if tex19 is not None: return Image.fromarray(np.dstack([tex19, a]), 'RGBA')       # a 2K19 pack: the colour is the pack's own texture, not a vertex colour or a flat dye
    streak = np.asarray(G.filter(ImageFilter.GaussianBlur(2)).resize(size, Image.BOX)).astype(float) / 255
    root = np.asarray(R.resize(size, Image.BOX)).astype(float) / 255
    sh = np.clip(0.55 * root + 1.6 * streak, 0, 1.4)
    baked = None
    try:
        import src19
        k19 = src19.is_2k19_folder(os.path.dirname(os.path.dirname(sm.path)))
    except Exception: k19 = False
    if k19: log('  %s: 2K19 pack - no vertex colour, flat colour from the pack texture' % sm.key)
    else:
        try: baked = bake_vertex_color(sm, size)
        except Exception as e: log('  %s: vertex colour bake failed (%s), using the flat hair colour' % (sm.key, e))
    if baked is not None and baked.mean() > 12:
        base = baked.astype(float); log('  %s: hair colour baked from the mesh vertex paint (mean %d %d %d)' % (sm.key, *base.reshape(-1, 3).mean(0)))
        col = np.clip(base, 0, 255).astype(np.uint8)                                            # the mesh's own vertex colour, only a faint strand streak on top
    else: col = np.clip(rgb[None, None, :] * (0.55 + 0.75 * sh[..., None]), 0, 255).astype(np.uint8)
    if sm.role == 'beard':
        bp = beard_palette(sm)
        if bp is not None:
            ramp = bp[0]; w_, h_ = size; xs = np.minimum((np.arange(w_) * BEARD_BINS) // w_, BEARD_BINS - 1)
            tile = np.repeat(ramp[xs][None, :, :], h_, 0); return Image.fromarray(np.dstack([tile, np.full((h_, w_), 255, np.uint8)]), 'RGBA')
    if sm.role == 'beard' and baked is not None:                          # beard cards: the curls are too thin to survive 2K14's texture filtering (speckle) - fill every card solid, like the vertex-paint view
        try:
            from scipy.ndimage import binary_closing, binary_opening
            _, cover = bake_vertex_color(sm, size, with_cover=True)
            m = binary_opening(binary_closing(cover, iterations=2), iterations=1)
            a = m.astype(np.uint8) * 255
        except Exception as e: log('  %s: solid beard cards failed (%s)' % (sm.key, e))
    return Image.fromarray(np.dstack([col, a]), 'RGBA')


def thin_cards(pos, tris, max_verts):
    """drop whole connected strips (hair cards) until the vertex count fits"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    if len(np.unique(tris)) <= max_verts: return tris
    n = len(pos); a = np.concatenate([tris[:, 0], tris[:, 1]]); b = np.concatenate([tris[:, 1], tris[:, 2]])
    _, lab = connected_components(coo_matrix((np.ones(len(a)), (a, b)), shape=(n, n)), directed=False)
    tl = lab[tris[:, 0]]; comps = np.unique(tl); nv = {c: len(np.unique(tris[tl == c])) for c in comps}
    tot = sum(nv.values()); keep = set(comps); rng = np.random.RandomState(7); order = rng.permutation(comps)
    for c in order:
        if tot <= max_verts: break
        keep.discard(c); tot -= nv[c]
    return tris[np.isin(tl, list(keep))]


def compact(pos, nrm, uv, tris):
    u, inv = np.unique(tris, return_inverse=True)
    return pos[u], nrm[u], uv[u], inv.reshape(-1, 3)


# ======================================================================== the port
ROLE_TILE = {'head': 'head', 'body': 'body'}
def tile_of(sm):
    if sm.role in ROLE_TILE: return ROLE_TILE[sm.role]
    m = sm.key.lower().split('__')[0]; m = m[2:] if m.startswith('m_') else m
    if 'outfit' not in TILES and m not in TILES: m = {'tights': 'trunks', 'pants': 'trunks', 'trousers': 'trunks', 'tops': 'jacket'}.get(m, m)            # long legwear shares the legwear tile
    return m if m in TILES else None


def paste_tile(canvas, img, tile, mode='RGBA'):
    x, y, w, h = tile
    canvas.paste(img.resize((w, h), Image.LANCZOS).convert(mode), (x, y))


FILL_BLACK_SKIN = False
SKIN_DARK = 50                                  # pixels darker than this (max channel) in big islands are clothing-covered skin; tattoo ink is lighter and must survive


def _smooth_fill(img, hole):
    """paint `hole` pixels with the smooth average colour of the surrounding skin (no smeared tattoo / edge colours, no dark blotches)"""
    from scipy.ndimage import gaussian_filter
    valid = (~(hole > 0)).astype(float) * (img.max(2) >= 85); f = img.astype(float); out = f.copy(); todo = hole > 0
    for sig in (10, 28, 80):
        w = gaussian_filter(valid, sig); ok = todo & (w > 0.05)
        if not ok.any(): continue
        for c in range(3): out[..., c][ok] = (gaussian_filter(f[..., c] * valid, sig) / np.maximum(w, 1e-4))[ok]
        todo = todo & ~ok
    return np.clip(out, 0, 255).astype('u1')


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
    from scipy import ndimage as _ndi                                                     # large near-black islands are clothing-covered skin (Cena's shoulders): paint them over too
    lab_, nl_ = _ndi.label(_ndi.binary_closing(body.max(2) < SKIN_DARK, iterations=1))
    if nl_:
        big_ = np.isin(lab_, [i for i, n_ in enumerate(np.bincount(lab_.ravel())) if i and n_ >= 400]); dark = np.maximum(dark, big_.astype('u1'))
    dark = _ndi.binary_dilation(dark > 0, structure=np.ones((7, 7), bool)).astype('u1')
    if FILL_BLACK_SKIN: inp = _smooth_fill(body, dark); a[y0:y1, x0:x1] = inp        # off by default: no colour of the mod's texture is painted over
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


def skeleton_targets(mc, bip):
    """world positions the 2K14 skeleton is moved to so that it carries the 2K26 body: torso, head, shoulders and hips sit exactly on the 2K26 joints; each limb keeps the
    2K26 bone LENGTHS but points along the 2K14 rest direction (T-pose), so 2K14 animations still pose arms and legs correctly. Fingers / face bones follow their parents."""
    mp_, direct_ = bone_map_2k26(mc.bones, bip); P26 = world_mats(mc.bones); Wb = world_mats(bip); ix = {b['name']: i for i, b in enumerate(bip)}
    i26 = {}
    for i, b in enumerate(mc.bones):
        if direct_[i]: i26.setdefault(bip[mp_[i]]['name'], i)
    q26 = lambda n: np.asarray(P26[i26[n]][3, :3], float)
    t = {}
    for n in ('Bip Pelvis', 'Bip Spine', 'Bip Spine1', 'Bip Neck', 'Bip Head'):
        if n in i26: t[n] = q26(n)
    for S in ('L', 'R'):
        for chain in (['Bip %s Clavicle', 'Bip %s UpperArm', 'Bip %s Forearm', 'Bip %s Hand'], ['Bip %s Thigh', 'Bip %s Calf', 'Bip %s Foot', 'Bip %s Toe0']):
            names = [c % S for c in chain]
            if any(n not in i26 or n not in ix for n in names): continue
            t[names[0]] = q26(names[0]); t[names[1]] = q26(names[1])                   # clavicle / shoulder (hip / thigh) exactly on the 2K26 joint
            if 'Clavicle' in names[0] and 'Bip Spine1' in t:                           # 2K14 animates the clavicle from the spine axis (the 2K26 sternum joint sits ~6 cm in front and
                c_ = t[names[0]].copy(); c_[2] = t['Bip Spine1'][2]; t[names[0]] = c_      # makes the shoulders roll forward / the upper back look bent): keep the pivot on the spine axis
            for a, b in zip(names[1:], names[2:]):
                d = np.asarray(Wb[ix[b]][3, :3] - Wb[ix[a]][3, :3], float); d /= max(np.linalg.norm(d), 1e-9)
                t[b] = t[a] + d * np.linalg.norm(q26(b) - q26(a))
    return t


def fit_bones(x, m, targets):
    """Move the bones of a 2K14 model onto world positions `targets` {bone name: xyz} (rotations unchanged, unlisted bones keep their local offsets and follow their parents).
    Returns (patched bytes, Wold, Wnew); only the bone translations of the file are changed."""
    from jboy19 import euler_matrix
    bones = m['bones']; nb = len(bones); Wold = world_mats(bones); Wnew = [None] * nb; Tnew = np.zeros((nb, 3))
    for k, b in enumerate(bones):
        R = euler_matrix(b['E']); q = b['parent']
        if b['name'] in targets:
            P = np.asarray(targets[b['name']], float); T = P if q < 0 else (P - Wnew[q][3, :3]) @ Wnew[q][:3, :3].T
        else: T = np.array(b['T'], float)
        M = np.eye(4); M[:3, :3] = R; M[3, :3] = T; Wnew[k] = M if q < 0 else M @ Wnew[q]; Tnew[k] = T
    y = bytearray(x); bp = int.from_bytes(x[40:44], 'big') + 8
    for k in range(nb):
        if np.abs(Tnew[k] - np.array(bones[k]['T'])).max() > 1e-6: struct.pack_into('>fff', y, bp + 80 * k + 16, *Tnew[k])
    return bytes(y), Wold, Wnew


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


def eye_forward(head_pos, eye_pos, proud=0.25):
    """push every eyeball forward (z is negative-forward) until its front sits just proud of the lid surface around it - after the retarget the balls end up behind the head's
    eye openings and show as black sockets"""
    out = eye_pos.copy()
    for sgn in (1, -1):
        sel = out[:, 0] * sgn > 0
        if not sel.any(): continue
        c = out[sel].mean(0); near = head_pos[np.hypot(head_pos[:, 0] - c[0], head_pos[:, 1] - c[1]) < 1.4]
        if len(near) < 8: continue
        surf = np.percentile(near[:, 2], 3); dz = (surf - proud) - out[sel][:, 2].min()
        if dz < 0: out[sel, 2] += dz
    return out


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
    if any(np.linalg.norm(dv) > 3.0 for _, dv in res): return None                       # a 'slit' more than 3 cm from the eyeball is the mouth / brow, not an eyelid: trust the retarget
    return res



def list_meshes(mod_folder, attire=None):
    """[(material, role, triangles)] of every mesh of a 2K26 mod that the porter can place in a 2K14 pack"""
    engine.ATTIRE = attire
    ms = engine.ModSource(mod_folder, log=lambda *a: None); choose_layout(ms)
    return [(s.key, s.role, int(s.tris)) for s in ms.meshes if s.role in USE_DEFAULT and s.tris > 0 and tile_of(s)]


USE_DEFAULT = ('head', 'body', 'gear_body', 'gear_bottoms', 'gear_shoes', 'gear_knee', 'gear_wrist')


def ycl_freedom_at(ms, bip, ycl_path, P):
    """0..1 for every point of P: how far the mod's own .ycl simulation lets the cloth there swing (None when the .ycl has no proxy that matches a mesh of the mod)"""
    import hairycl
    from scipy.spatial import cKDTree as _KC
    G, F = [], []
    for nm_, arr in hairycl.freedom(ycl_path).items():
        px = [s_ for s_ in ms.meshes if s_.material == nm_ and s_.n == len(arr)]
        if px:
            g_ = src_geometry(px[0], bip, log=lambda *a: None, max_tris=200000)[0]
            if len(g_) == len(arr): G.append(g_); F.append(arr)
    if not G: return None
    _d, _i = _KC(np.concatenate(G)).query(P, k=4)
    return np.concatenate(F)[_i].mean(1)


def cloth_build(xh, mh, tpl, log):
    """add the cloth meshes collected in CLOTH_GEO to a hair model: spring bones hung from Bip Spine, cloth skinned to them -> (xh2, mh2, [meshes]) or None"""
    if not CLOTH_GEO: return None
    mh = read_jboy(xh)
    from scipy.cluster.vq import kmeans2
    g = CLOTH_GEO[0]; used = np.unique(g['tris']); remap = -np.ones(len(g['pos']), int); remap[used] = np.arange(len(used))
    P = g['pos'][used]; N = g['nrm'][used]; UV = g['uv'][used]; TR = remap[g['tris']]; fr = g['fr'][used]
    np.random.seed(3); k = min(9, max(1, len(P) // 40))
    _, lab = kmeans2(P[:, [0, 2]].astype(float), k, minit='++', seed=3)
    anchors = []
    for c in range(9):
        m_ = lab == (c % k)
        if not m_.any(): m_ = np.ones(len(P), bool)
        q = P[m_]; anchors.append(((q[:, 0].mean(), q[:, 1].min(), q[:, 2].mean()), float(q[:, 1].max() - q[:, 1].min())))
    spine = [i for i, b_ in enumerate(mh['bones']) if b_['name'] == 'Bip Spine'][0]
    ex = hairphys.extend_cloth(xh, mh, anchors, root=spine)
    if not ex: return None
    x2, m2, bpos, root, chains = ex
    ps = hairphys.skin_smooth(P, N, UV, TR, np.zeros(len(P), bool), bpos, root, chains, fr)
    log('  CLOTH (experimental): %d vertices / %d triangles of %s hang on %d spring-bone chains' % (len(P), len(TR), g['key'], len(chains)))
    return x2, m2, [make_mesh14(tpl, q['pos'], q['nrm'], q['uv'], q['tris'], q['palette'], q['si'], q['wt']) for q in ps]


def run(base_path, mod_folder, out_path, use=USE_DEFAULT, log=print, select=None, hair=True, hair_color=None, max_hair_verts=11000, keep_skeleton=False, convert_eyes=False, capture=None, retarget=1.0, hair_fill=None, attire=None, fit_skeleton=False):
    global KEEP_SKELETON, RETARGET_STRENGTH, HAIR_FILL
    CLOTH_GEO.clear()
    engine.ATTIRE = attire
    if keep_skeleton: fit_skeleton = True                                               # keeping the 2K26 alignment now means moving the 2K14 bones onto it (a raw 2K26 mesh on the untouched 2K14 bones turns arms inward and stretches fingers)
    if fit_skeleton: keep_skeleton = False
    if hair_fill: HAIR_FILL = int(hair_fill) | 1
    KEEP_SKELETON = bool(keep_skeleton); RETARGET_STRENGTH = float(retarget)
    d = open(base_path, 'rb').read(); secs = read_pac(d); sec = secs[0]
    mem = {m['id']: m for m in sec['mem']}; main = sec['mem'][0]; x = main['data']; m = read_jboy(x)
    bip = m['bones']; raw = [raw_mesh(x, m, i) for i in range(m['count'])]
    tpl_body, tpl_head = raw[1], raw[5]
    ms = engine.ModSource(mod_folder, log=lambda *a: None); choose_layout(ms)
    skel_targets = None
    if fit_skeleton:                                                                   # move the 2K14 skeleton first; the meshes are then retargeted onto it (limbs turned to the T-pose, torso / head untouched)
        bm = [s for s in ms.meshes if s.role == 'body']
        if bm:
            skel_targets = skeleton_targets(bm[0].mcd, bip)
            x, Wo, Wn = fit_bones(x, m, skel_targets); m = read_jboy(x); bip = m['bones']
            log('skeleton: %d joints of the 2K14 skeleton placed on the 2K26 body (largest move %.1f), limbs kept in the 2K14 T-pose direction' % (len(skel_targets), max(np.linalg.norm(Wn[k][3, :3] - Wo[k][3, :3]) for k in range(len(Wo)))))
    sel = [s for s in ms.meshes if s.role in use and s.tris > 0 and tile_of(s) and (select is None or s.key in select)]
    _DONOR[:] = [s for s in sel if s.role == 'body'][:1]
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
    eye_img = None
    if convert_eyes and any(s.role == 'head' for s in sel):
        for t in (t for t in ms.meshes if t.role == 'eyes' and t.tris > 0):
            f_ = engine.find_texture(t, engine.COLOR_KINDS)
            if f_:
                eye_img = TX.decode(open(f_, 'rb').read()).convert('RGB').resize((EYE_TILE[2], EYE_TILE[3]), Image.LANCZOS)
                col.paste(eye_img.convert('RGBA'), (EYE_TILE[0], EYE_TILE[1])); log('  tile eyes     <- %s' % os.path.basename(f_)); break
    hair_src = []; hair_alpha = {}
    if hair:
        hsel = [t for t in ms.meshes if t.role in ('hair', 'beard') and t.tris > 0]                # hair / beard are not in the mesh list: the Hair option decides
        hsel.sort(key=lambda t: (t.role != 'beard', not hair_map_path(t, 'rai')))                   # the beard picks its tile first (it was left with a tiny one); meshes without a hair map go last
        used = [TILES[t] for t in done] + [EYE_TILE]                  # the eye texture lives in the free corner of the atlas: hair must never be painted over it
        for t in hsel:
            grid = [(x, y, 512, 256) for y in range(0, 1024, 256) for x in range(0, 2048, 512)] + [(x, y, 256, 256) for y in range(0, 1024, 256) for x in range(0, 2048, 256)]
            grid += [(x, y, 256, 128) for y in range(0, 1024, 128) for x in range(0, 2048, 256)] + [(x, y, 128, 128) for y in range(0, 1024, 128) for x in range(0, 2048, 128)] + [(x, y, 128, 64) for y in range(0, 1024, 64) for x in range(0, 2048, 128)]     # crowded atlas: smaller tiles, so a beard still gets one
            if not hair_map_path(t, 'rai'): grid = [(x, y, 64, 64) for y in range(0, 1024, 64) for x in range(0, 2048, 64)]               # solid cards need no room
            slot = next((c for c in (HAIR_SLOTS if hair_map_path(t, 'rai') else []) + grid if not any(_overlap(c, u) for u in used) and not any(_overlap(c, u) for u in TILES.values())), None)
            if slot is None: log('  no free atlas tile for %s' % t.key); continue
            used.append(slot); im = hair_tile_image(t, (slot[2], slot[3]), hair_color or hair_rgb_of(t) or HAIR_COLOR, log)
            col.paste(im, (slot[0], slot[1])); hair_src.append((t, slot)); hair_alpha[slot] = im.split()[3]; log('  tile %-9s <- %s_rai.dds (hair cards)' % (t.key, t.key))
    if any(s.role in ('head', 'body') for s in sel): col = fix_skin(col, cody_col)     # attire-only mods leave the base's own skin alone
    col = col.convert('RGBA')
    col_dds = TX.encode_mips(col.convert('RGBA'), 'DXT1')
    # the base's own 512x512 normal / mask stay untouched; only the tiles we replaced are written back (RGB and alpha resized separately:
    # resizing RGBA premultiplies by the (low) alpha and destroys the normal map, which is what made the eyes and skin look wrong)
    nrm_small = cody_nrm.convert('RGBA').copy(); msk_small = cody_msk.convert('RGB').copy()
    for t in done:
        X, Y, W, H = TILES[t]; box = (X // 4, Y // 2, (X + W) // 4, (Y + H) // 2); sz = (box[2] - box[0], box[3] - box[1])
        tn = nrm.crop((X, Y, X + W, Y + H)); rgb = tn.convert('RGB').resize(sz, Image.BOX); al = tn.split()[3].resize(sz, Image.BOX)
        if t in ('head', 'body'):                      # skin: the downsampled normal is noisy (blocky squares in game): blur it and halve its strength
            from PIL import ImageFilter
            ar = np.asarray(rgb.filter(ImageFilter.GaussianBlur(1.2))).astype(float)
            ar[..., :2] = 128 + (ar[..., :2] - 128) * 0.5; ar[..., 2] = 255 - (255 - ar[..., 2]) * 0.5
            rgb = Image.fromarray(np.clip(ar, 0, 255).astype('u1'), 'RGB')
        rgb.putalpha(al); nrm_small.paste(rgb, box[:2])
        msk_small.paste(msk.convert('RGB').crop((X, Y, X + W, Y + H)).resize(sz, Image.BOX), box[:2])
    for slot, al in hair_alpha.items():          # the base's hair cards keep their strand mask in the normal map's alpha too: write ours there (flat normal), or Cody's old strands would clip our cards
        box = (slot[0] // 4, slot[1] // 2, (slot[0] + slot[2]) // 4, (slot[1] + slot[3]) // 2); sz = (box[2] - box[0], box[3] - box[1])
        tile = Image.new('RGBA', sz, (128, 128, 255, 255)); tile.putalpha(al.resize(sz, Image.BOX)); nrm_small.paste(tile, box[:2])
    nrm_dds = TX.encode_mips(nrm_small, 'DXT5'); msk_dds = TX.encode_mips(msk_small, 'DXT1')
    pass

    # ---- meshes ------------------------------------------------------------------------------------------
    new = []
    keep = [0, 9, 13, 14]                                                             # eye, mouth bag, teeth (their UVs stay in the untouched part of the atlas)
    if not any(s.role in ('head', 'body') for s in sel):                              # attire-only mod: keep every mesh of the base pack, add the gear
        keep = list(range(len(raw))); log('attire-only mod: keeping all base meshes')
    fit = {}; conv_eyes = []
    if any(s.role == 'head' for s in sel):                                              # fit the base's eyes / mouth parts to the new head
        for role, bi in (('eyes', 0), ('mouthbag', 9)):
            ss = [t for t in ms.meshes if t.role == role and t.tris > 0]
            if not ss: continue
            if role == 'eyes' and convert_eyes:                                           # the mod's own eye meshes replace the base eyes
                hp = [src_geometry(t, bip, log=log)[0] for t in ms.meshes if t.role == 'head' and t.tris > 0]
                fol = None
                try:                                                                           # the eyes move with the head's own retarget displacement, so they keep the exact 2K26 position relative to the face
                    ht_ = max([t for t in ms.meshes if t.role == 'head' and t.tris > 0], key=lambda t: t.tris)
                    hr_ = engine.src_arrays(ht_)[0]; hn_ = src_geometry(ht_, bip, log=lambda *a: None)[0]
                    if len(hr_) == len(hn_): fol = (hr_, hn_)
                except Exception as ex: log('  eyes: head-follow unavailable (%s)' % ex)
                geo = [src_geometry(t, bip, log=log, follow=fol) for t in ss]; allp = np.concatenate([g[0] for g in geo])
                tg = None                                                                    # the mod's eyes stay exactly where the 2K26 model has them (the slit search moved them ~0.7 cm inward)
                for g in geo:
                    if tg:
                        for sgn, dv in tg: g[0][g[0][:, 0] * sgn > 0] += dv
                if hp:                                                                         # depth: the eye front sits EYE_GAP behind the lid surface; both eyes get the same push (symmetry)
                    H_ = max(hp, key=len); ap = np.concatenate([g[0] for g in geo]); dzs = []
                    gap = EYE_GAP                                                                # the gap the mod's own eyes have to its own lids (raw 2K26 data) is reproduced
                    try:
                        hs_ = max([t for t in ms.meshes if t.role == 'head' and t.tris > 0], key=lambda t: t.tris); rh = engine.src_arrays(hs_)[0]
                        re_ = np.concatenate([engine.src_arrays(t)[0] for t in ss]); gs_ = []
                        for sgn in (1, -1):
                            e_ = re_[re_[:, 0] * sgn > 0]; c0 = e_.mean(0); n0 = rh[np.hypot(rh[:, 0] - c0[0], rh[:, 1] - c0[1]) < 1.0]
                            if len(n0) >= 8: gs_.append(e_[:, 2].min() - np.percentile(n0[:, 2], 3))
                        if gs_: gap = float(np.clip(np.mean(gs_) * EYE_PUSH, 0.2, 0.8)); log('  eye depth taken from the 2K26 mod: %.2f cm behind the lids' % gap)
                    except Exception as ex: log('  eye depth: default (%s)' % ex)
                    for sgn in (1, -1):
                        sel_ = ap[:, 0] * sgn > 0
                        if not sel_.any(): continue
                        c_ = ap[sel_].mean(0); nr_ = H_[np.hypot(H_[:, 0] - c_[0], H_[:, 1] - c_[1]) < 1.0]
                        if len(nr_) >= 8: dzs.append((np.percentile(nr_[:, 2], 3) + gap) - ap[sel_][:, 2].min())
                    if dzs:
                        dz_ = float(np.clip(np.mean(dzs), -2.4, 0.0))
                        for g in geo: g[0][:, 2] += dz_
                        log('  eyes moved %.2f cm forward to sit in the lids' % -dz_)
                if EYE_GROW != 1.0:                                                            # grow each eyeball about its own centre
                    ap = np.concatenate([g[0] for g in geo])
                    for sgn in (1, -1):
                        if (ap[:, 0] * sgn > 0).any():
                            c_ = ap[ap[:, 0] * sgn > 0].mean(0)
                            for g in geo:
                                q = g[0][:, 0] * sgn > 0; g[0][q] = c_ + (g[0][q] - c_) * EYE_GROW
                if EYE_DY or EYE_ROLL:
                    ap = np.concatenate([g[0] for g in geo])
                    for sgn in (1, -1):
                        c_ = ap[ap[:, 0] * sgn > 0].mean(0); th = np.radians(EYE_ROLL) * sgn; cs, sn = np.cos(th), np.sin(th)
                        for g in geo:
                            q = g[0][:, 0] * sgn > 0; r_ = g[0][q] - c_
                            g[0][q] = c_ + np.stack([r_[:, 0] * cs - r_[:, 1] * sn, r_[:, 0] * sn + r_[:, 1] * cs + EYE_DY, r_[:, 2]], 1)
                conv_eyes.extend(zip(ss, geo)); log('  eyes: converting the mod\'s %d eye mesh(es)' % len(ss)); continue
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
                    if len(gp) != len(bp) or len(ss) > 1:                                                # 2K25 eyes are other meshes: put each base eyeball exactly where the mod's eye is, at the mod's eye size
                        q = bp.copy()
                        for sgn in (1, -1):
                            a_, b_ = gp[gp[:, 0] * sgn > 0], q[q[:, 0] * sgn > 0]
                            if len(a_) and len(b_):
                                s_ = float(np.mean((a_.max(0) - a_.min(0)) / np.maximum(b_.max(0) - b_.min(0), 1e-3)))
                                q[q[:, 0] * sgn > 0] = a_.mean(0) + (b_ - b_.mean(0)) * float(np.clip(s_, 0.5, 1.3))
                        gp = q
                    fit[bi] = gp
                else: fit[bi] = bp + (gp - bp).mean(0)
                if role == 'mouthbag':
                    ext = lambda v: np.maximum(v.max(0) - v.min(0), 1e-3)
                    sc_ = np.clip(ext(gp) / ext(bp), 0.6, 1.15); sc_[1] = 1.0 if sc_[1] > 0.9 else sc_[1]      # the mod's mouth can be narrower than the base's: teeth / tongue are scaled with it, so they stay inside the lips
                    cb, cg = bp.mean(0), gp.mean(0)
                    for bj in (13, 14):                                                   # teeth / tongue follow the mouth bag (shift + width / depth)
                        tp = mesh_geometry(x, m, bj)[0]; fit[bj] = cg + (tp - cb) * (sc_ * 0.96)
                    log('  teeth / tongue scaled to the new mouth: x %.2f  y %.2f  z %.2f' % tuple(sc_ * 0.96))
                log('  fitted %s to the new head (shift %.2f)' % (role, np.linalg.norm((gp - bp).mean(0))))
    _hs = [t for t in sel if t.role == 'head']
    if _hs and fit:                                                                    # mouth bag / teeth / tongue must stay behind the new head's lips: anything that pokes out of the surface is pushed back in
        try:
            from scipy.spatial import cKDTree as _K2
            _hg = src_geometry(max(_hs, key=lambda t: t.tris), bip, log=lambda *a: None); _Hp, _Hn = _hg[0], -_hg[1]; _tr = _K2(_Hp); _moved = 0
            for _bi in (9, 13, 14):
                try: v = (fit[_bi] if _bi in fit else mesh_geometry(x, m, _bi)[0]).copy()                  # the mod brought no mouth parts: the base's own are checked too
                except Exception: continue
                dd, ii = _tr.query(v, k=3); nn = _Hn[ii].mean(1); nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-6)
                sd = ((v - _Hp[ii].mean(1)) * nn).sum(1); bad = (sd > -0.3) & (dd[:, 0] < 0.9)
                if bad.any(): v[bad] -= nn[bad] * (sd[bad] + 0.45)[:, None]; _moved += int(bad.sum()); fit[_bi] = v
            if _moved: log('  mouth parts: %d vertices pushed back behind the lips' % _moved)
        except Exception as ex: log('  mouth fit skipped (%s)' % ex)
    for i in keep:
        if i == 0 and conv_eyes: continue
        new.append(_set_positions(raw[i], fit[i]) if i in fit else raw[i])
    if conv_eyes:
        for t, (pos, nrm_f, uv, tris, ob, ow) in conv_eyes:
            uv2 = np.stack([(EYE_TILE[0] + np.clip(uv[:, 0], 0, 1) * EYE_TILE[2]) / ATLAS[0], (EYE_TILE[1] + np.clip(uv[:, 1], 0, 1) * EYE_TILE[3]) / ATLAS[1]], 1) if eye_img is not None else \
                np.stack([0.7552 + uv[:, 0] * 0.052, 0.261 + uv[:, 1] * 0.1036], 1)
            for tsel in split_parts(ob, ow, tris):
                P, N, UV, TR, pal, si, wt = extract_part(pos, nrm_f, uv2, tris, ob, ow, tsel)
                new.insert(0, make_mesh14(raw[0], P, N, UV, TR, pal, si, wt))
            log('  %-14s %5d verts (converted eye mesh)' % (t.key, len(pos)))
    stats = []
    follow = None
    hs_ = [t for t in sel if t.role == 'head']
    if hs_:
        hsrc = engine.src_arrays(hs_[0])[0]; hnew = src_geometry(hs_[0], bip, log=log)[0]
        if len(hsrc) == len(hnew): follow = (hsrc, hnew)
    TK = [src_geometry(s, bip, log=log) for s in sel if s.role in ('gear_bottoms', 'gear_shoes')]
    if TK:
        from scipy.spatial import cKDTree as _KD
        TP = np.concatenate([g[0] for g in TK]); TNn = np.concatenate([-g[1] for g in TK]); TT = _KD(TP); T_Y0 = TP[:, 1].min() + 2.0                # tights top edge (y is negative-up)
    SHG = [src_geometry(s, bip, log=log)[0] for s in sel if s.role == 'gear_shoes']
    SHY = None
    if SHG:
        _sp = np.concatenate(SHG); SHY = (_sp[:, 1].min() + 0.25 * (_sp[:, 1].max() - _sp[:, 1].min()), _sp[:, 0].min() - 2.0, _sp[:, 0].max() + 2.0)   # y below the shoe collar (y is negative-up)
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
    _glove_done = set()
    GLX0 = {}                                                                          # a glove cut from the outfit carries the whole hand with its fingers (as in 2K26): the bare 2K14 hand under it must go, or its fingers poke out of the glove
    for _g in ([q for q in sel if q.role == 'gear_wrist' and getattr(q, 'parent', None)] if HIDE_HANDS else []):
        try:
            _gp = src_geometry(_g, bip, log=lambda *a: None)[0]
            for _sg in (1, -1):
                _m = _gp[:, 0] * _sg > 0
                if _m.any(): GLX0[_sg] = min(GLX0.get(_sg, 1e9), float(np.abs(_gp[_m, 0]).min()))
        except Exception as ex: log('  glove hand cut skipped (%s)' % ex)
    for s in sel:
        T = TILES[tile_of(s)]
        _built = None
        for _lim in (None, 45000, 30000, 20000, 12000, 8000):                               # a part above 65000 vertices cannot be stored: decimate that piece until it fits
            _built = []
            try:
                pos, nrm_f, uv, tris, ob, ow = src_geometry(s, bip, max_tris=_lim, log=log, follow=(follow if (follow is not None and 'mask' in s.key.lower()) else None))
                if MKP is not None and s.role == 'head': pos = tuck_under(pos, MKP, MKN, log, ymax=MKY)
                if s.role == 'gear_wrist' and getattr(s, 'parent', None) and GLOVE_ALIGN:               # a glove cut from the outfit: put it on each hand exactly where it sits on the hand in 2K26 (same offset to the hand, scaled to the 2K14 hand)
                    try:
                        _bs = [q for q in sel if q.role == 'body']
                        if _bs:
                            _rb = engine.src_arrays(_bs[0])[0]; _tb = src_geometry(_bs[0], bip, log=lambda *a: None)[0]; _rg = engine.src_arrays(s)[0]
                            if len(_rg) == len(pos):
                                _k = np.abs(_tb[:, 0]).max() / np.abs(_rb[:, 0]).max(); pos = pos.copy()
                                for _sg in (1, -1):
                                    _hr = _rb[:, 0] * _sg > 0.72 * np.abs(_rb[:, 0]).max(); _ht = _tb[:, 0] * _sg > 0.72 * np.abs(_tb[:, 0]).max(); _gm = _rg[:, 0] * _sg > 0; _gt = pos[:, 0] * _sg > 0
                                    if _hr.any() and _ht.any() and _gm.any():
                                        _d = (_rg[_gm].mean(0) - _rb[_hr].mean(0)) * _k - (pos[_gt].mean(0) - _tb[_ht].mean(0)); pos[_gt] += _d
                                        _r0, _r1 = 0.72 * np.abs(_rb[:, 0]).max(), np.abs(_rb[:, 0]).max(); _t0, _t1 = 0.72 * np.abs(_tb[:, 0]).max(), np.abs(_tb[:, 0]).max()       # then stretch the glove along the arm so its cuff and its finger end land where they do on the hand (2K14 hands are longer / shorter than 2K26's)
                                        _a = (np.abs(_rg[_gm, 0]) - _r0) / (_r1 - _r0); _gi = np.where(_gm)[0]
                                        if True: pos[_gi, 0] = _sg * (_t0 + _a * (_t1 - _t0)); _glove_done.add(id(s))
                                        log('  %s: %s glove aligned to the hand (moved %.1f %.1f %.1f)' % (s.key, 'left' if _sg > 0 else 'right', _d[0], _d[1], _d[2]))
                    except Exception as ex: log('  glove alignment skipped (%s)' % ex)
                if s.role.startswith('gear') and GLOVE_SHIFT and id(s) not in _glove_done:                                  # gloves / wraps sat too far back on the arm (fingers stuck out in front): slide everything out on the hands towards the fingertips
                    _gl = np.zeros(len(pos), bool)                                                         # move whole connected pieces only (moving single vertices tore the wrist tape apart)
                    try:
                        _nc, _tl = engine._components(pos, tris)
                        for _c in range(_nc):
                            _vi = np.unique(tris[_tl == _c])
                            if np.abs(pos[_vi, 0].mean()) > GLOVE_X0: _gl[_vi] = True
                    except Exception: _gl = np.abs(pos[:, 0]) > GLOVE_X0
                    if _gl.any(): pos = pos.copy(); pos[_gl, 0] += np.sign(pos[_gl, 0]) * GLOVE_SHIFT; log('  %s: %d glove vertices moved %.1f towards the fingertips' % (s.key, int(_gl.sum()), GLOVE_SHIFT))
                if GLX0 and s.role == 'body':
                    _kk = np.ones(len(tris), bool)
                    for _sg, _x0 in GLX0.items(): _kk &= ~((pos[tris, 0] * _sg > _x0 + 0.5).all(1))
                    log('  body: removed %d hand triangles hidden inside the gloves' % (~_kk).sum()); tris = tris[_kk]
                if TK and s.role == 'body':                                                   # skin under tight legwear would poke through it
                    dt_, it_ = TT.query(pos); sdt_ = ((pos - TP[it_]) * TNn[it_]).sum(1)              # only skin that is really INSIDE the cloth goes (the old 2 cm radius tore the skin open at the hems / leg openings)
                    bur = (dt_ < 0.9) & (sdt_ < 0.0) & (pos[:, 1] > T_Y0 + 1.0)
                    if SHY is not None: bur |= (pos[:, 1] > SHY[0] + 0.0)                                                    # the whole foot below the shoe collar is hidden in the shoe: no skin may poke through its seams
                    kt = ~bur[tris].all(1); log('  body: removed %d triangles under the tights' % (~kt).sum()); tris = tris[kt]
                if JK and s.role == 'body':                                                   # drop skin triangles buried under the jacket (they poke through it when animated)
                    dj, ij = JT.query(pos); sdj = ((pos - JP[ij]) * JN[ij]).sum(1)
                    buried = (dj < 1.0) & (sdj < 0.0)
                    keep_t = ~buried[tris].all(1); log('  body: removed %d buried triangles' % (~keep_t).sum()); tris = tris[keep_t]
                uv2 = np.stack([(T[0] + uv[:, 0] * T[2]) / ATLAS[0], (T[1] + uv[:, 1] * T[3]) / ATLAS[1]], 1)
                if CLOTH_PHYS and s.role == 'gear_body' and any(k_ in s.key.lower() for k_ in CLOTH_KEYS) and not CLOTH_GEO:      # EXPERIMENT: the part of the jacket the .ycl lets swing becomes spring-bone cloth in the hair model
                    try:
                        import hairycl
                        _yp = hairycl.find_ycl(s.path); _fc = ycl_freedom_at(ms, bip, _yp, pos) if _yp else None
                        if _fc is not None:
                            _ysp = [w_[3, 1] for w_, b_ in zip(world_mats(bip), bip) if b_['name'] == 'Bip Spine1'][0]
                            _ct = (_fc[tris] > CLOTH_FREE).all(1) & (pos[tris, 1] > _ysp).all(1)
                            if _ct.sum() > 60:
                                CLOTH_GEO.append(dict(key=s.key, pos=pos, nrm=nrm_f, uv=uv2, tris=tris[_ct], fr=_fc)); tris = tris[~_ct]
                                log('  %s: %d of %d triangles (below the chest, free in the .ycl) are cut off as swinging cloth' % (s.key, int(_ct.sum()), len(_ct)))
                            else: log('  %s: no swinging cloth found in the .ycl' % s.key)
                    except Exception as ex: log('  cloth split skipped (%s)' % ex)
                tpl = tpl_head if s.role == 'head' else tpl_body
                ov = {}
                if s.role.startswith('gear'):
                    feel = 'leather' if s.role in ('gear_shoes', 'gear_knee') else 'cloth'
                    ov = {k: fl(v) for k, v in GEAR_SPEC[feel].items()}
                elif s.role in ('body', 'head'):
                    ov = {k: fl(v) for k, v in SKIN_SPEC.items()}
                parts = cap_parts(split_parts(ob, ow, tris), tris, pos, log=log)
                for pi, tsel in enumerate(parts):
                    P, N, UV, TR, pal, si, wt = extract_part(pos, nrm_f, uv2, tris, ob, ow, tsel)
                    if len(P) > PART_VERT_LIMIT: raise _TooBig()
                    _built.append(make_mesh14(tpl, P, N, UV, TR, pal, si, wt, overrides=ov))
                stats.append((s.key, len(pos), len(tris), len(parts)))
                log('  %-14s %5d verts %5d tris -> %d mesh parts (palette <= %d bones)' % (s.key, len(pos), len(tris), len(parts), PAL_MAX))
                new.extend(_built); break
            except _TooBig:
                log('  %s: a part is over %d vertices - decimating it (the game crashed on parts of ~24000+)' % (s.key, PART_VERT_LIMIT)); continue
        else: raise SystemExit('part too large even after decimation: ' + s.key)
    y = build14(m, x, new)
    main['data'] = y
    # hair model (member 0x2710, its own 7-bone skeleton): the mod's hair / beard cards, all weighted to the head bone
    for mid, mm in mem.items():
        if mid == 0x2710:
            xh = mm['data']; mh = read_jboy(xh); rh = [raw_mesh(xh, mh, i) for i in range(mh['count'])]
            parts = []
            if hair_src:
                head_i = [i for i, b_ in enumerate(mh['bones']) if b_['name'] == 'Bip Head'][0]
                share = {t.key: (len(hair_src) and 1.0 / len(hair_src)) for t, _ in hair_src}
                if len(hair_src) == 2: share = {hair_src[0][0].key: 0.62, hair_src[1][0].key: 0.38}
                beard_pal = {t.key: beard_palette(t) for t, _ in hair_src if t.role == 'beard'}
                face_tree = None
                try:
                    _hh = [q for q in sel if q.role == 'head']
                    if _hh:
                        _hg2 = src_geometry(max(_hh, key=lambda q: q.tris), bip, log=lambda *a: None); from scipy.spatial import cKDTree as _KF; face_tree = (_KF(_hg2[0]), _hg2[0], -_hg2[1])
                except Exception as _ex: face_tree = None
                for t, T in hair_src:
                    pos, nrm_f, uv, tris, ob, ow = src_geometry(t, bip, log=log, follow=follow)
                    tris = thin_cards(pos, tris, int(min(max_hair_verts, 64000) * share[t.key]))          # one hair mesh holds at most 65535 vertices
                    if t.key.endswith('_Beard') and getattr(t, 'parent', None): tris = thin_cards(pos, tris, int(len(np.unique(tris)) * BEARD_DENSITY))        # stubble cut out of a hair mesh: opaque cards would look like mud patches, so only part of them is kept
                    beard_idx = np.unique(tris); _bp = beard_pal.get(t.key)
                    if _bp is not None and len(_bp[1]) != len(pos): beard_pal[t.key] = None
                    pos, nrm_f, uv, tris = compact(pos, nrm_f, uv, tris)
                    if face_tree is not None:                                          # stubble / beard cards lying on the skin: settle them flush on the new head surface (they were floating or sunk, which looked like misplaced patches)
                        try:
                            _d, _i = face_tree[0].query(pos, k=3); _nn = face_tree[2][_i].mean(1); _nn /= np.maximum(np.linalg.norm(_nn, axis=1, keepdims=True), 1e-6)
                            _sd = ((pos - face_tree[1][_i].mean(1)) * _nn).sum(1); _near = (_d[:, 0] < FACE_SNAP) & (np.abs(_sd) < FACE_SNAP)
                            pos = pos.copy(); pos[_near] -= _nn[_near] * (_sd[_near] - 0.4)[:, None]
                            if _near.any(): log('  %s: %d vertices settled onto the face surface' % (t.key, int(_near.sum())))
                        except Exception as ex: log('  face snap skipped (%s)' % ex)
                    uv2 = np.stack([(T[0] + uv[:, 0] * T[2]) / ATLAS[0], (T[1] + uv[:, 1] * T[3]) / ATLAS[1]], 1)
                    if t.role == 'beard' and beard_pal.get(t.key) is not None:
                        _vc = beard_pal[t.key][1][beard_idx]; _ramp = beard_pal[t.key][0].astype(float)
                        _bin = np.argmin(np.abs(_vc.sum(1)[:, None] - _ramp.sum(1)[None, :]), 1)
                        uv2 = np.stack([(T[0] + (_bin + 0.5) / BEARD_BINS * T[2]) / ATLAS[0], np.full(len(_bin), (T[1] + 0.5 * T[3]) / ATLAS[1])], 1)
                    parts.append((pos, nrm_f, uv2, tris)); log('  %-14s %5d verts %5d tris (hair cards)' % (t.key, len(pos), len(tris)))
                off = np.cumsum([0] + [len(q[0]) for q in parts])
                P = np.concatenate([q[0] for q in parts]); N = np.concatenate([q[1] for q in parts]); UVh = np.concatenate([q[2] for q in parts])
                TR = np.concatenate([q[3] + o for q, o in zip(parts, off)])
                hair_w2 = None; hair_rest = None
                try:                                                                       # long hair must not sink into the body: push it out of the skin / clothes, and let the lower part follow the neck / spine instead of staying rigid on the head
                    from scipy.spatial import cKDTree as _KB
                    _sp, _sn = [], []
                    for _q in sel:
                        if _q.role in ('body', 'gear_body', 'gear_bottoms') and _q.tris > 0:
                            _g = src_geometry(_q, bip, log=lambda *a: None, max_tris=20000); _sp.append(_g[0]); _sn.append(-_g[1])
                    if _sp and face_tree is not None:
                        _sp = np.concatenate(_sp); _sn = np.concatenate(_sn); _sn /= np.maximum(np.linalg.norm(_sn, axis=1, keepdims=True), 1e-6)
                        _hy = face_tree[1][:, 1]; _top = _hy.min(); _chin = _top + 0.62 * (_hy.max() - _top)
                        _d, _i = _KB(_sp).query(P, k=1); _s = ((P - _sp[_i]) * _sn[_i]).sum(1)
                        hair_rest = np.where(P[:, 1] > _chin, np.clip(1.0 - (_d - 3.0) / 10.0, 0, 1), 0.0) if HAIR_REST else None
                        _hit = (P[:, 1] > _chin) & (_d < 4.0) & (_s < HAIR_BODY_GAP)
                        P = P.copy(); P[_hit] += _sn[_i][_hit] * (HAIR_BODY_GAP - _s[_hit])[:, None]
                        log('  hair: %d vertices pushed out of the body (%.1f gap)' % (int(_hit.sum()), HAIR_BODY_GAP))
                        _nb = [i for i, b_ in enumerate(mh['bones']) if b_['name'] in ('Bip Spine1', 'Bip Neck')]
                        _sb = [i for i, b_ in enumerate(mh['bones']) if b_['name'] == 'Bip Spine1']
                        if HAIR_FOLLOW and _sb:
                            _t = np.clip((P[:, 1] - _chin) / max(0.25 * (float(P[:, 1].max()) - _chin), 1.0), 0, 1); _t = _t * _t * (3 - 2 * _t)       # smooth: hair at the chin stays with the head, everything lower rides on the spine
                            hair_w2 = (_sb[0], _t)
                except Exception as ex: log('  hair / body push skipped (%s)' % ex)
                slots = rh[0]['slots']; si = -np.ones((len(P), slots), int); si[:, 0] = 0
                wt = np.zeros((len(P), slots)); wt[:, 0] = 1.0
                pal_h = [head_i]
                if hair_w2 is not None and slots > 1:
                    pal_h = [head_i, hair_w2[0]]; si[:, 1] = 1; wt[:, 1] = hair_w2[1]; wt[:, 0] = 1.0 - hair_w2[1]
                elif hair_w2 is not None:                                                  # only one bone per vertex available: the lower hair belongs wholly to the spine
                    pal_h = [head_i, hair_w2[0]]; si[:, 0] = (hair_w2[1] > 0.5).astype(int)
                log('  hair skin: %d slots per vertex, %d of %d hair vertices ride on the spine' % (slots, int((hair_w2[1] > 0.5).sum()) if hair_w2 is not None else 0, len(P)))
                if skel_targets: xh = fit_bones(xh, mh, skel_targets)[0]
                ph = None
                if HAIR_PHYS and not CLOTH_GEO:                                                              # animated hair: hair-bone chains + skin weights on them + SpringHairSetting / Collision files (see hairphys.py)
                    try: ph = hairphys.extend(xh, read_jboy(xh))
                    except Exception as ex: log('  animated hair skipped (%s)' % ex)
                if ph:
                    static = np.zeros(len(P), bool)
                    for (t_, _), o0, o1 in zip(hair_src, off[:-1], off[1:]):
                        if t_.role == 'beard' or 'brow' in t_.key.lower() or t_.key.endswith('_Beard'): static[o0:o1] = True
                    x2, m2, bpos, head_b, chains = ph
                    fr = None
                    if HAIR_YCL:                                                       # how much each hair vertex may swing = how far it is from the pinned particles of the mod's own .ycl hair simulation
                        try:
                            import hairycl
                            yp = hairycl.find_ycl(hair_src[0][0].path)
                            if yp:
                                G, F = [], []
                                for nm_, arr in hairycl.freedom(yp).items():
                                    px = [s_ for s_ in ms.meshes if s_.material == nm_ and s_.n == len(arr)]
                                    if px:
                                        g_ = src_geometry(px[0], bip, log=lambda *a: None, max_tris=200000)[0]
                                        if len(g_) == len(arr): G.append(g_); F.append(arr)
                                if G:
                                    from scipy.spatial import cKDTree as _KY; _d, _i = _KY(np.concatenate(G)).query(P, k=4); fr = np.concatenate(F)[_i].mean(1)
                                    log('  hair movement taken from %s: %d simulation vertices, %.0f%% of the hair swings freely' % (os.path.basename(yp), sum(len(a) for a in F), 100 * float((fr > 0.5).mean())))
                                else: log('  .ycl found but it has no hair proxy matching a mesh of the mod - using the default hair movement')
                        except Exception as ex: log('  hair .ycl skipped (%s)' % ex)
                    if HAIR_BLEND:
                        _spn = [i for i, b_ in enumerate(mh['bones']) if b_['name'] == 'Bip Spine1']
                        ps = hairphys.skin_smooth(P, N, UVh, TR, static, bpos, head_b, chains, fr, body=hair_rest, body_bone=(_spn[0] if _spn else None))
                    else: ps = hairphys.skin(P, N, UVh, TR, static, bpos, head_b, chains, fr)
                    mm['data'] = build14(m2, x2, [make_mesh14(rh[0], q['pos'], q['nrm'], q['uv'], q['tris'], q['palette'], q['si'], q['wt']) for q in ps])
                    hairphys.add_members(sec)
                    log('  animated hair: %d hair-bone chains, hair cut in %d meshes (%s vertices), spring settings + body collision added' % (len(chains), len(ps), '+'.join(str(len(q['pos'])) for q in ps)))
                else:
                    _cb = cloth_build(xh, mh, rh[0], log) if CLOTH_GEO else None
                    if _cb: mm['data'] = build14(_cb[1], _cb[0], [make_mesh14(rh[0], P, N, UVh, TR, pal_h, si, wt)] + _cb[2]); hairphys.add_members(sec)
                    else: mm['data'] = build14(mh, xh, [make_mesh14(rh[0], P, N, UVh, TR, pal_h, si, wt)])
            else:
                if skel_targets: xh = fit_bones(xh, mh, skel_targets)[0]
                _cb = cloth_build(xh, mh, rh[0], log) if CLOTH_GEO else None
                if _cb: mm['data'] = build14(_cb[1], _cb[0], [hidden_mesh14(rh[0])] + _cb[2]); hairphys.add_members(sec)
                else: mm['data'] = build14(mh, xh, [hidden_mesh14(rh[0])])
        elif mid == 0x4e20 and skel_targets:                                              # eyelash model: bones follow, its vertices are carried along with their own skin weights
            xe = mm['data']; me_ = read_jboy(xe); xe2, Wo, Wn = fit_bones(xe, me_, skel_targets)
            REL = np.array([np.linalg.inv(Wo[k]) @ Wn[k] for k in range(len(Wo))]); new_e = []
            for i_ in range(me_['count']):
                rm = raw_mesh(xe, me_, i_); pos_, _n, _uv, _t, bone_, wt_ = mesh_geometry(xe, me_, i_); ph = np.concatenate([pos_, np.ones((len(pos_), 1))], 1); d_ = np.zeros_like(pos_)
                for sl in range(wt_.shape[1]):
                    mk_ = wt_[:, sl] > 0
                    if mk_.any(): d_[mk_] += wt_[mk_, sl, None] * (np.einsum('ni,nij->nj', ph[mk_], REL[bone_[mk_, sl]])[:, :3] - pos_[mk_])
                new_e.append(_set_positions(rm, pos_ + d_))
            mm['data'] = build14(me_, xe2, new_e)
    # texture containers
    def rebuild(mid, repl):
        b = mem[mid]['data']; ents = []
        for name, off, size in parse_tex_container(b): ents.append((name, repl.get(name, b[off:off + size])))
        mem[mid]['data'] = build_container(ents)
    rebuild(0xc, {'color': col_dds}); rebuild(0xa, {'normal': nrm_dds, 'Mask': msk_dds})
    if capture is not None:                                                                # building one attire of a two-attire pack: hand the section back
        capture.append(sec); return stats
    out = write_pac(d, secs)
    open(out_path, 'wb').write(out)
    log('wrote %s  (%d bytes; base was %d)' % (out_path, len(out), len(d)))
    return stats


MAIN_BUDGET = 3300000
SHAPE_RETARGET = True                                                              # True: keep the mod's body shape on the 2K14 rig (rotate/stretch per bone); False: plain joint displacement
RETARGET_STRENGTH = 1.0                                                            # 1 = full move onto the 2K14 skeleton, 0 = keep the 2K26 body as authored, between = blend (keeps 2K25 proportions, less pose mismatch)
KEEP_SKELETON = False                                                              # True: keep the mod's own 2K26 rest-pose alignment (no retarget onto the 2K14 skeleton)
EYE_TILE = (1546, 267, 108, 107)                                                   # the base's eye texture region in the colour atlas          # bytes of the decoded main model; packs with a 3.20 MB model load, a 3.57 MB one crashed


def run_fit(base_path, mod_folder, out_path, budget=None, log=print, select=None, max_quality=False, **kw):
    engine.ATTIRE = kw.get('attire')
    """run() repeated with smaller triangle limits on clothing meshes until the main model fits the size budget (head and body keep their detail)"""
    global MAX_TRIS_BY_MATERIAL, MAX_TRIS
    if max_quality:                                    # only absurd pieces (over 60000 triangles; tights over 20000) are reduced: everything else is ported in full
        saved_all = (MAX_TRIS, dict(MAX_TRIS_BY_MATERIAL)); MAX_TRIS = MAX_Q_TRIS; MAX_TRIS_BY_MATERIAL = {'tights': MAX_Q_TIGHTS}; kw.setdefault('max_hair_verts', MAX_Q_HAIR)
        try:
            stats = run(base_path, mod_folder, out_path, log=log, select=select, **kw)
            size = len(kw['capture'][-1]['mem'][0]['data']) if kw.get('capture') is not None else len(read_pac(open(out_path, 'rb').read())[0]['mem'][0]['data'])
            log('main model %.2f MB (maximum quality, no limit)' % (size / 1e6))
            return stats
        finally: MAX_TRIS, MAX_TRIS_BY_MATERIAL = saved_all[0], saved_all[1]
    budget = MAIN_BUDGET if budget is None else budget
    ms = engine.ModSource(mod_folder, log=lambda *a: None); role = {s.key: s.role for s in ms.meshes}
    saved = dict(MAX_TRIS_BY_MATERIAL); lim = {}
    try:
        for attempt in range(5):
            MAX_TRIS_BY_MATERIAL = dict(saved); MAX_TRIS_BY_MATERIAL.update({k.lower().replace('m_', '', 1): v for k, v in lim.items()})
            if kw.get('capture') is not None: del kw['capture'][:]
            stats = run(base_path, mod_folder, out_path, log=log, select=select, **kw)
            size = len(kw['capture'][-1]['mem'][0]['data']) if kw.get('capture') is not None else len(read_pac(open(out_path, 'rb').read())[0]['mem'][0]['data'])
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



def _run_pack(base_path, mod_folder, out_path, ring_select, entrance_select, budget=None, log=print, **kw):
    """ONE .pac holding the ring attire (first section) and the entrance attire (second section), like the packs that carry both.
    ring_select / entrance_select: iterables of mesh keys (None = every mesh; empty = that attire is not ported).  With only one of them
    the result is an ordinary single-attire pack."""
    jobs = [(n, s) for n, s in (('ring', ring_select), ('entrance', entrance_select)) if s is None or len(list(s)) > 0]
    if not jobs: raise ValueError('nothing selected')
    if len(jobs) == 1:
        n, s = jobs[0]; log('--- %s attire only' % n)
        return run_fit(base_path, mod_folder, out_path, budget=budget, log=log, select=None if s is None else set(s), **kw)
    secs = []
    for n, s in jobs:
        log('--- %s attire -> section %d of the pack' % (n, len(secs) + 1)); cap = []
        run_fit(base_path, mod_folder, out_path, budget=budget, log=log, select=None if s is None else set(s), capture=cap, **kw)
        secs.append(cap[-1])
    d = open(base_path, 'rb').read(); out = write_pac(d, secs)
    open(out_path, 'wb').write(out); log('wrote %s  (%d bytes, ring attire + entrance attire)' % (out_path, len(out)))
    return out_path


PAC_LIMIT = 20.0e6        # a finished .pac is kept under 20 MB (decimal): above that the port is repeated with a smaller budget


def run_pack(base_path, mod_folder, out_path, ring_select, entrance_select, budget=None, log=print, **kw):
    import os
    log('limits from %s' % (BUDGET_FILE_USED or 'built-in defaults (no budget.json found)'))
    budget = MAIN_BUDGET if budget is None else budget
    for attempt in range(5):
        res = _run_pack(base_path, mod_folder, out_path, ring_select, entrance_select, budget=budget, log=log, **kw)
        size = os.path.getsize(out_path)
        if size <= PAC_LIMIT: return res
        log('the .pac is %.1f MB - over the 20 MB limit: porting again at a smaller size' % (size / 1e6))
        kw['max_quality'] = False; budget = int(budget * min(0.9, 0.97 * PAC_LIMIT / size))
    log('WARNING: could not get the .pac under 20 MB')
    return res


# ---- budget.json: every size limit in one editable file (next to the .exe, or in the tool folder) ----
MAX_Q_TRIS = 60000; MAX_Q_TIGHTS = 20000; MAX_Q_HAIR = 60000
BUDGET_FILE_USED = None


def load_budget_file():
    """read budget.json (searched next to the exe first, then in the tool folder) and apply it to the limits above"""
    global HAIR_REST, HAIR_BLEND, HAIR_YCL, HAIR_PHYS, HAIR_BODY_GAP, HAIR_FOLLOW, BEARD_DENSITY, GLOVE_ALIGN, GLOVE_SHIFT, GLOVE_X0, PART_VERT_LIMIT, HAIR_GAIN, FILL_BLACK_SKIN, MAIN_BUDGET, PAC_LIMIT, MAX_TRIS, CUT_BIG_PIECES, SKIN_DARK, MAX_Q_TRIS, MAX_Q_TIGHTS, MAX_Q_HAIR, BUDGET_FILE_USED
    import json, os, sys
    dirs = []
    if getattr(sys, 'frozen', False): dirs.append(os.path.dirname(sys.executable))
    dirs += [os.getcwd(), os.path.dirname(os.path.abspath(__file__))]
    for d in dirs:
        p = os.path.join(d, 'budget.json')
        if not os.path.isfile(p): continue
        try:
            b = json.load(open(p, encoding='utf-8'))
            if 'main_model_budget_mb' in b: MAIN_BUDGET = int(float(b['main_model_budget_mb']) * 1e6)
            if 'pac_limit_mb' in b: PAC_LIMIT = float(b['pac_limit_mb']) * 1e6
            if 'normal_max_triangles_per_piece' in b: MAX_TRIS = int(b['normal_max_triangles_per_piece'])
            if 'maximum_quality_max_triangles_per_piece' in b: MAX_Q_TRIS = int(b['maximum_quality_max_triangles_per_piece'])
            if 'maximum_quality_tights_triangles' in b: MAX_Q_TIGHTS = int(b['maximum_quality_tights_triangles'])
            if 'maximum_quality_hair_vertices' in b: MAX_Q_HAIR = int(b['maximum_quality_hair_vertices'])
            if 'cut_big_pieces_into_parts' in b: CUT_BIG_PIECES = bool(b['cut_big_pieces_into_parts'])
            if 'align_gloves_to_hands' in b: GLOVE_ALIGN = bool(b['align_gloves_to_hands'])
            if 'split_hair_and_gloves' in b: engine.SPLIT_PIECES = bool(b['split_hair_and_gloves'])
            if 'hair_blend' in b: HAIR_BLEND = bool(b['hair_blend'])
            if 'hair_from_ycl' in b: HAIR_YCL = bool(b['hair_from_ycl'])
            if 'hair_physics' in b: HAIR_PHYS = bool(b['hair_physics'])
            if 'hair_swing' in b: hairphys.SWING = float(min(1.0, max(0.0, b['hair_swing'])))
            if 'cloth_physics' in b: CLOTH_PHYS = bool(b['cloth_physics'])
            if 'cloth_free' in b: CLOTH_FREE = float(b['cloth_free'])
            if 'hair_rests_on_body' in b: HAIR_REST = bool(b['hair_rests_on_body'])
            if 'hair_collision_scale' in b: hairphys.COLL_SCALE = max(1.0, float(b['hair_collision_scale']))
            if 'hair_root_fade' in b: hairphys.HEAD_FADE = max(0.3, float(b['hair_root_fade']))
            if 'hair_body_gap' in b: HAIR_BODY_GAP = float(b['hair_body_gap'])
            if 'hair_follows_spine' in b: HAIR_FOLLOW = bool(b['hair_follows_spine'])
            if 'stubble_density' in b: BEARD_DENSITY = float(b['stubble_density'])
            if 'glove_shift' in b: GLOVE_SHIFT = float(b['glove_shift'])
            if 'glove_starts_at_arm_x' in b: GLOVE_X0 = float(b['glove_starts_at_arm_x'])
            if 'max_vertices_per_part' in b: PART_VERT_LIMIT = int(b['max_vertices_per_part'])
            if 'hair_beard_brightness' in b: HAIR_GAIN = float(b['hair_beard_brightness'])
            if 'paint_over_black_skin_areas' in b: FILL_BLACK_SKIN = bool(b['paint_over_black_skin_areas'])
            if 'skin_black_threshold' in b: SKIN_DARK = int(b['skin_black_threshold'])
            BUDGET_FILE_USED = p; return p
        except Exception as ex:
            print('budget.json could not be read (%s) - using the built-in limits' % ex)
    return None


load_budget_file()


if __name__ == '__main__':
    base, mod, out = sys.argv[1:4]
    run(base, mod, out)
