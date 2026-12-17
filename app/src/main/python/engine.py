import re
"""WWE 2K26 mod -> WWE 2K19 pack porter (engine, no GUI).

scan_base(pac)            -> BasePac   (what the 2K19 pack contains: models, textures, tables)
scan_mod(folder)          -> ModSource (every mesh of the 2K26 mod with a guessed role)
run_port(base,mod,sel,..) -> writes the new .pac
"""
import os, re, struct, time
import numpy as np
from scipy.spatial import cKDTree
from PIL import Image
from jboy19 import read_jboy, mesh_arrays
from jboy19_write import build, raw_mesh
from pac19 import read_pac, inflate, write_pac
from mcd26 import Mcd
from transfer import transfer_mesh, surface_weights, topk
from strips import stripify
import textures as TX

PRIM = 0x06000000
SPLIT_LIMIT = 60000          # 2K19 meshes use 16-bit indices (max 65535 vertices): bigger meshes are cut into parts of at most this many
_LOG = print


def _f(i): return struct.unpack('>f', struct.pack('>I', i & 0xffffffff))[0]
def _i(f): return struct.unpack('>I', struct.pack('>f', float(f)))[0]


def union_sphere(w, pos):
    """the game culls a mesh by the bounding sphere in its record (words 42-45): grow the template's sphere so the new vertices are inside it"""
    c1 = np.array([_f(w[42]), _f(w[43]), _f(w[44])]); r1 = _f(w[45])
    if not np.isfinite(r1) or not np.all(np.isfinite(c1)) or r1 <= 0: c1, r1 = pos.mean(0), 0.0
    c2 = (pos.min(0) + pos.max(0)) / 2; r2 = float(np.linalg.norm(pos - c2, axis=1).max()); d = float(np.linalg.norm(c2 - c1))
    if d + r2 <= r1: return c1, r1
    if d + r1 <= r2: return c2, r2
    r = (d + r1 + r2) / 2; return c1 + (c2 - c1) * ((r - r1) / d), r


def split_parts(pos, tris, limit=SPLIT_LIMIT):
    """cut a triangle list into parts that each use at most `limit` vertices (median cuts along the longest axis) -> [(vertex_indices, local_triangles)]"""
    out = []; stack = [np.arange(len(tris))]
    while stack:
        ids = stack.pop(); t = tris[ids]; used = np.unique(t)
        if len(used) <= limit or len(ids) < 2:
            out.append((used, np.searchsorted(used, t))); continue
        c = pos[t].mean(1); ax = int(np.argmax(c.max(0) - c.min(0))); order = np.argsort(c[:, ax]); half = len(order) // 2
        stack += [ids[order[half:]], ids[order[:half]]]
    return sorted(out, key=lambda p: p[0][0])

ROLE_LABELS = {
    'skip': 'Skip', 'head': 'Head', 'body': 'Body', 'eyes': 'Eyes', 'teeth': 'Teeth', 'mouthbag': 'Mouthbag',
    'tongue': 'Tongue', 'eyelash': 'Eyelashes / eyelids',
    'gear_body': 'Gear: top / body piece', 'gear_bottoms': 'Gear: trunks / pants', 'gear_shoes': 'Gear: boots / shoes',
    'gear_knee': 'Gear: kneepads (L/R split)', 'gear_wrist': 'Gear: wrist / elbow (L/R split)',
    'hair': 'Hair', 'beard': 'Beard / facial hair'}
BASE_ROLES = ['skip', 'head', 'body', 'eyes', 'teeth', 'mouthbag', 'tongue', 'eyelash']
GEAR_ROLES = ['skip', 'gear_body', 'gear_bottoms', 'gear_shoes', 'gear_knee', 'gear_wrist', 'hair', 'beard']
BASE_GROUPS = {'head': ('m_head',), 'body': ('m_body',), 'eyes': ('m_eye',), 'teeth': ('m_teeth',),
               'mouthbag': ('m_mouthbag',), 'tongue': ('m_tongue',)}
GEAR_GROUP = {'gear_body': 'M_Body', 'gear_bottoms': 'M_Bottoms', 'gear_shoes': 'M_Shoes',
              'gear_knee': ('M_L_Kneepad', 'M_R_Kneepad'), 'gear_wrist': ('M_L_Wrist', 'M_R_Wrist')}
FEEL_MR = {'cloth': (0, 223, 215), 'leather': (0, 181, 176)}   # medians of an official pack's bottoms_mr / shoes_mr (G = roughness: 0 shiny ... 255 matte)
GEAR_GROUPS = {'m_bottoms', 'm_shoes', 'm_l_kneepad', 'm_r_kneepad', 'm_l_wrist', 'm_r_wrist'}
CORE_GROUPS = {'m_head', 'm_body', 'm_eye', 'm_mouthbag', 'm_teeth', 'm_tongue', 'm_lowhead'}
COLOR_KINDS = ('_color', '_diffuse', '_albedo', '_col', '_d', '')
FLOW_KINDS = ('_flow',)
RAI_KINDS = ('_rai',)
MASK_KINDS = ('_alpha', '_opacity', '_mask')
NORMAL_KINDS = ('_nrm', '_normal', '_norm', '_n')


class PortError(Exception):
    pass


# =============================================================================================== scanning
def is_strip_table(b):
    return len(b) > 0x78 and struct.unpack_from('<IIII', b, 0) == (0, 12, 1, 76) and b[20:22] == b'M_'


class BasePac:
    """A WWE 2K19 character .pac, sorted into base model / gear models / eyelash model / hair model / textures."""

    def __init__(self, path):
        self.path = path
        with open(path, 'rb') as f: magic = f.read(4)
        if magic != b'EPK8':
            raise PortError('%s is not a WWE 2K19 character .pac (no EPK8 header).' % os.path.basename(path))
        try:
            self.orig, self.members = read_pac(path)
        except Exception as e:
            d0 = open(path, 'rb').read(0x4100)
            raise PortError('Could not read the pack structure (%s). Header: %s. Pack size %d bytes. If this is a normal WWE 2K19 wrestler .pac, please send it so the reader can be extended.'
                            % (e, d0[:16].hex(' '), os.path.getsize(path)))
        self.model, self.tables = {}, []
        self.tex_i = self.base_i = self.lash_i = self.hair_i = None
        self.tex_idx = []; self.gear = []; self.other = []; self.hair_models = []
        self.report = []
        for i, m in enumerate(self.members):
            b = inflate(m); kind = None
            if b[:4] == b'JBOY':
                try:
                    pm = read_jboy(b); self.model[i] = (b, pm)
                    kind = 'model: %d meshes (%s), %d bones' % (pm['count'], ', '.join(sorted({p['group'] for p in pm['meshes']}))[:70], pm['nbones'])
                except Exception as e:
                    kind = 'JBOY model that could not be parsed (%s)' % e
            elif TX.is_texture_member(b):
                self.tex_idx.append(i); kind = 'texture table (%d textures)' % struct.unpack_from('<I', b, 0)[0]
            elif is_strip_table(b):
                self.tables.append(i); kind = 'index-range table ' + b[20:36].split(b'\0')[0].decode('latin1')
            else:
                strs = re.findall(rb'[A-Za-z_][A-Za-z0-9_.]{4,}', b[:4096])[:4]
                kind = 'other data, starts %s %s' % (b[:8].hex(), [x.decode() for x in strs])
            self.report.append('  member %2d  id 0x%-5x  %9d bytes  %s' % (i, m['id'], len(b), kind))
        self.tex_i = self.tex_idx[0] if self.tex_idx else None
        for i, (b, pm) in self.model.items():
            gl = [p['group'].lower() for p in pm['meshes']]
            if 'm_head' in gl and 'm_body' in gl:
                if self.base_i is None or pm['nbones'] > self.model[self.base_i][1]['nbones']:
                    self.base_i = i
            elif any('eyelas' in g for g in gl):
                self.lash_i = i
            elif any('hair' in g for g in gl):
                self.hair_models.append(i)
                if self.hair_i is None: self.hair_i = i
            elif set(gl) & GEAR_GROUPS and pm['count'] > 0:
                self.gear.append(i)
            else:
                self.other.append(i)
        if self.base_i is None:
            raise PortError('This pack has no base model (a model with M_Head + M_Body meshes). Is it a WWE 2K19 wrestler .pac?')

    def attire_in_base(self):
        """indices of attire meshes that live inside the base model itself (some packs keep the clothes there)"""
        pm = self.model[self.base_i][1]
        return [i for i, p in enumerate(pm['meshes']) if p['group'].lower() not in CORE_GROUPS and not p['group'].lower().startswith('m_transb')]

    def describe_hair(self, i):
        pm = self.model[i][1]
        return 'model #%d  (%d bones; %s)' % (i, pm['nbones'], ', '.join('%s %d verts' % (p['group'], p['n']) for p in pm['meshes']))

    def describe_gear(self, i):
        if i == self.base_i:
            return 'the BASE model itself  (%d attire meshes are inside it)' % len(self.attire_in_base())
        pm = self.model[i][1]
        return 'model #%d  (%d meshes: %s)' % (i, pm['count'], ', '.join(sorted({p['group'] for p in pm['meshes']})))

    def summary(self):
        pm = self.model[self.base_i][1]
        s = ['Base model: %d meshes, %d bones, %d morph shapes' % (pm['count'], pm['nbones'], len(pm['shapes']))]
        s.append('  meshes: ' + ', '.join('%s(%d)' % (p['group'], p['n']) for p in pm['meshes']))
        s.append('Eyelash model: %s' % ('yes' if self.lash_i is not None else 'none'))
        s.append('Hair models: %d%s' % (len(self.hair_models), '' if not self.hair_models else '  (' + '; '.join(self.describe_hair(i) for i in self.hair_models) + ')'))
        s.append('Separate gear models: %d   |   attire meshes inside the base model: %d' % (len(self.gear), len(self.attire_in_base())))
        s.append('Textures inside this pack: %s' % ('yes, %d texture member(s)' % len(self.tex_idx) if self.tex_idx else 'NO - use the "Texture pack" field if they are in a separate .pac, otherwise they are exported as DDS files'))
        return s


class SrcMesh:
    pass


ATTIRE = None          # name of the attire folder to read when a mod holds several (None = the first one)


def list_attires(folder):
    """attire folders of a 2K26 mod: every folder that directly holds an .mcd and is not the BaseModel (a mod can carry two or more attires)"""
    import src19
    folder = src19.prepare(folder) or folder                                          # a 2K19 pack (.pac) is unpacked into a 2K26-like folder first
    out = set()
    for root, _, files in os.walk(folder):
        if any(f.lower().endswith(('.mcd', '.jboy')) for f in files):
            rel = os.path.relpath(root, folder)
            if 'basemodel' not in rel.lower(): out.add(rel)
    return sorted(out)


class ModSource:
    """Every mesh of every .mcd found in a 2K26 mod folder."""

    def __init__(self, folder, log=print):
        import src19
        folder = src19.prepare(folder) or folder
        self.folder, self.meshes, self.skipped = folder, [], []
        paths = []
        for root, _, files in os.walk(folder):
            for f in sorted(files):
                if f.lower().endswith(('.mcd', '.jboy')):
                    paths.append(os.path.join(root, f))
        if not paths:
            raise PortError('No .mcd files found in that folder.')
        att = list_attires(folder)
        if len(att) > 1:                                                                  # several attires: only the chosen one (default: the first) is read, never a mix
            want = [a_ for a_ in str(ATTIRE or '').split('|') if a_ in att] or [att[0]]                # 'a|b' reads several attires together (e.g. a separate jacket pack)
            use = '|'.join(want)
            paths = [p for p in paths if 'basemodel' in os.path.relpath(p, folder).lower() or os.path.relpath(os.path.dirname(p), folder) in want]
            log('  mod has %d attires %s - using %s' % (len(att), att, use))
        for p in sorted(paths):
            rel = os.path.relpath(p, folder)
            try:
                mc = src19.Mcd19(p) if p.lower().endswith('.jboy') else Mcd(p)
            except Exception as e:
                log('  skipped %s (%s)' % (rel, e)); self.skipped.append(rel); continue
            low = rel.lower()
            kind = 'base' if 'basemodel' in low else 'attire'
            for k, mb in enumerate(mc.meshes):
                sm = SrcMesh()
                sm.path, sm.rel, sm.kind, sm.mcd, sm.k = p, rel, kind, mc, k
                sm.material, sm.n = mb['material'], mb['n']
                lod = [l for l in mc.lods[0] if l['mesh'] == k] if mc.lods else []
                sm.tris = len(lod[0]['tri']) if lod else 0
                sm.role = guess_role(kind, sm.material, mc, k)
                sm.feel = 'leather' if sm.role in ('gear_shoes', 'gear_knee') else 'cloth'
                sm.include = sm.role != 'skip' and sm.tris > 0
                sm.obj = mc.obj_of(k) if mc.lods else ''
                sm.key = sm.material
                self.meshes.append(sm)
            self._unique_keys(p, [m_ for m_ in self.meshes if m_.path == p])
        seen_ = {}
        for m_ in self.meshes:                                                           # the same mesh name in two attires (two jackets): the later one gets a suffix
            if m_.kind != 'attire': continue
            n_ = seen_.get(m_.key, 0) + 1; seen_[m_.key] = n_
            if n_ > 1: m_.key = '%s__%d' % (m_.key, n_)
        if not self.meshes:
            raise PortError('No readable meshes found.')
        if SPLIT_PIECES:
            try: split_pieces(self, log)
            except Exception as ex: log('  splitting skipped (%s)' % ex)


SPLIT_PIECES = True                      # budget.json: split_hair_and_gloves


def _components(pos, tri):
    """connected pieces of a triangle list (vertices welded by position): label per triangle"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    key = np.round(pos * 100).astype(np.int64); _, inv = np.unique(key, axis=0, return_inverse=True); inv = np.asarray(inv).reshape(-1)
    t = inv[tri]; n = int(inv.max()) + 1
    a = coo_matrix((np.ones(len(t) * 3), (np.r_[t[:, 0], t[:, 1], t[:, 2]], np.r_[t[:, 1], t[:, 2], t[:, 0]])), shape=(n, n))
    nc, lab = connected_components(a, directed=False)
    return nc, lab[t[:, 0]]


def _child(sm, suffix, role, tri_idx):
    import copy
    c = copy.copy(sm); c.key = sm.key + suffix; c.role = role; c.sub = np.asarray(tri_idx); c.tris = int(len(tri_idx)); c.parent = sm.key; c.include = c.tris > 0
    return c


def split_pieces(ms, log=print):
    """a hair mesh that also holds the beard and eyebrows, and a clothing mesh that also holds the gloves, are cut into their own pieces (positions untouched: each sits exactly where it is in 2K26)"""
    from scipy.spatial import cKDTree
    out = []; by = {}
    for m in ms.meshes: by.setdefault(m.role, []).append(m)
    eyes = [m for m in by.get('eyes', []) if m.tris > 0]; heads = [m for m in by.get('head', []) if m.tris > 0]; bodies = [m for m in by.get('body', []) if m.tris > 0]
    try:
        if eyes and heads:
            eye = src_arrays(eyes[0])[0]; hd = src_arrays(max(heads, key=lambda q: q.tris))[0]; ye, ze = eye[:, 1].mean(), eye[:, 2].mean(); ht = cKDTree(hd)
    except Exception: eyes = []
    for sm in list(ms.meshes):
        out.append(sm)
        if getattr(sm, 'sub', None) is not None or sm.tris <= 0: continue
        try:
            if sm.role == 'hair' and eyes and heads and sm.tris > 600:
                pos, _, _, tri = src_arrays(sm); nc, tl = _components(pos, tri)
                if nc < 20: continue
                cen = np.array([(pos[tri[tl == c]].reshape(-1, 3).mean(0) if (tl == c).any() else np.full(3, 1e6)) for c in range(nc)]); d, _ = ht.query(cen)
                beard = (cen[:, 1] > ye + 1.5) & (d < 1.2) & (cen[:, 2] < ze + 8) & (np.abs(cen[:, 0]) < 16)
                brow = (cen[:, 1] < ye - 1) & (cen[:, 1] > ye - 9) & (d < 1.0) & (cen[:, 2] < ze + 2) & (np.abs(cen[:, 0]) < 12) & ~beard
                if beard.sum() < 20 and brow.sum() < 20: continue
                pieces = [('_Beard', 'hair', beard[tl]), ('_Eyebrows', 'hair', brow[tl])]
                rest = ~(beard[tl] | brow[tl])
                if rest.sum() < 50: continue
                sm.sub = np.nonzero(rest)[0]; sm.tris = int(rest.sum())
                for suf, role, msk in pieces:
                    if msk.sum() >= 40: out.append(_child(sm, suf, role, np.nonzero(msk)[0]))
                log('  %s split into hair (%d tris), beard (%d) and eyebrows (%d)' % (sm.key, rest.sum(), (beard[tl]).sum(), (brow[tl]).sum()))
            elif sm.role == 'gear_body' and bodies and sm.tris > 600:
                pos, _, _, tri = src_arrays(sm); bx = np.abs(src_arrays(bodies[0])[0][:, 0]).max()
                nc, tl = _components(pos, tri)
                cen = np.array([(pos[tri[tl == c]].reshape(-1, 3).mean(0) if (tl == c).any() else np.full(3, 1e6)) for c in range(nc)])
                ext = np.array([(np.ptp(pos[tri[tl == c]].reshape(-1, 3)[:, 0]) if (tl == c).any() else 0.0) for c in range(nc)])
                glove = (np.abs(cen[:, 0]) > 0.62 * bx) & (ext < 0.3 * bx)
                tm = glove[tl]
                if tm.sum() < 150 or tm.sum() > 0.5 * len(tl): continue
                sm.sub = np.nonzero(~tm)[0]; sm.tris = int((~tm).sum())
                out.append(_child(sm, '_Gloves', 'gear_wrist', np.nonzero(tm)[0]))
                log('  %s split: gloves cut out (%d tris)' % (sm.key, tm.sum()))
            elif sm.role in ('gear_wrist', 'gear_knee', 'gear_shoes') and bodies and sm.tris > 100 and not getattr(sm, 'parent', None):
                # one mesh holding a left and a right piece (wrist tape, gloves, knee pads, boots ...): cut it in two FIRST, so each side is scaled / fitted on its own
                pos, _, _, tri = src_arrays(sm); bx = np.abs(src_arrays(bodies[0])[0][:, 0]).max()
                nc, tl = _components(pos, tri)
                if nc < 2: continue
                cen = np.array([(pos[tri[tl == c]].reshape(-1, 3).mean(0) if (tl == c).any() else np.full(3, 1e6)) for c in range(nc)])
                ext = np.array([(np.ptp(pos[tri[tl == c]].reshape(-1, 3)[:, 0]) if (tl == c).any() else 0.0) for c in range(nc)])
                far = (np.abs(cen[:, 0]) > 0.12 * bx) & (ext < 0.6 * bx)
                lm = (far & (cen[:, 0] > 0))[tl]; rm = (far & (cen[:, 0] < 0))[tl]
                if lm.sum() < 40 or rm.sum() < 40: continue
                mid = ~(lm | rm)
                if mid.sum() >= 40:
                    sm.sub = np.nonzero(mid)[0]; sm.tris = int(mid.sum())
                    out.append(_child(sm, '_L', sm.role, np.nonzero(lm)[0])); out.append(_child(sm, '_R', sm.role, np.nonzero(rm)[0]))
                else:
                    sm.sub = np.nonzero(lm)[0]; sm.tris = int(lm.sum()); out.append(_child(sm, '_R', sm.role, np.nonzero(rm)[0]))
                log('  %s cut in two before porting: left %d tris, right %d tris, middle %d' % (sm.key, lm.sum(), rm.sum(), mid.sum()))
        except Exception as ex: log('  split skipped for %s (%s)' % (sm.key, ex))
    ms.meshes[:] = out


def _mtl_names(path):
    """material names stored in the .mtls beside an .mcd (2K25 mods reuse one mesh name for several materials)"""
    f = os.path.splitext(path)[0] + '.mtls'
    if not os.path.isfile(f): return []
    b = open(f, 'rb').read(); i = b.find(b'MTL!', 4); head = b[4:i if i > 0 else len(b)]
    return [t.decode().split(':')[0] for t in re.findall(rb'[A-Za-z0-9_#. -]{2,}(?::skinned)?', head)]


def _unique_keys(self, path, ms):
    names = [s.material for s in ms]
    if len(set(names)) == len(names): return
    mt = _mtl_names(path); live = [s for s in ms if not s.material.lower().startswith('s_')]
    if len(mt) == len(live) and ms[0].kind == 'attire':
        for s, n in zip(live, mt): s.key = 'M_' + n
    else:
        seen = {}
        for s in ms:
            seen[s.material] = seen.get(s.material, 0) + 1
            if seen[s.material] > 1: s.key = '%s%d' % (s.material, seen[s.material])
ModSource._unique_keys = _unique_keys


def guess_role(kind, material, mc, k):
    m = material.lower(); m = m[2:] if m.startswith('m_') else m
    if kind == 'base':
        if 'lowhead' in m or 'caruncle' in m or 'eyeshadow' in m or 'loweyesh' in m: return 'skip'
        if 'lash' in m: return 'eyelash'
        if 'head' in m: return 'head'
        if 'body' in m: return 'body'
        if 'teeth' in m: return 'teeth'
        if 'mouthbag' in m: return 'mouthbag'
        if 'tongue' in m: return 'tongue'
        if 'eye' in m: return 'eyes'
        try:                                              # 'vector' etc.: tongue if its skin weights are on tongue bones
            mb = mc.meshes[k]; w = {}
            for b, x in zip(mb['sb'].ravel(), mb['sw'].ravel()):
                if x > 0: w[mc.bones[b]['name']] = w.get(mc.bones[b]['name'], 0) + x
            tot = sum(w.values()) or 1.0
            if sum(v for k_, v in w.items() if 'tongue' in k_.lower()) / tot > 0.3: return 'tongue'
        except Exception:
            pass
        return 'skip'
    if m.startswith('s_'): return 'skip'                  # cloth-simulation proxies
    if 'caruncle' in m: return 'skip'
    if any(t in m for t in ('beard', 'combin', 'stache', 'goatee', 'facial')): return 'beard'
    if m.endswith('fur') or '_fur' in m or m.startswith('fur'):                            # fur trim (boots, cuffs, collars) is skinned clothing: pinning it to the head bone left it floating beside the legs
        return 'gear_knee' if any(t in m for t in ('leg', 'knee', 'boot', 'shoe')) else 'gear_body'
    if any(t in m for t in ('hair', 'fur')): return 'hair'
    if 'knee' in m: return 'gear_knee'
    if any(t in m for t in ('wrist', 'glove', 'elbow', 'armband', 'wrap')): return 'gear_wrist'
    if any(t in m for t in ('shoe', 'boot')): return 'gear_shoes'
    if any(t in m for t in ('trunk', 'short', 'pant', 'bottom', 'brief', 'underwear', 'tight', 'skirt')): return 'gear_bottoms'
    return 'gear_body'


def find_texture(sm, kinds):
    d = os.path.join(os.path.dirname(sm.path), 'Textures')
    if not os.path.isdir(d):
        return None
    files = {f.lower(): f for f in os.listdir(d)}
    m = getattr(sm, 'key', sm.material).lower().split('__')[0]; m = m[2:] if m.startswith('m_') else m
    stems = []
    mat = (getattr(sm, 'material', '') or '').lower().split('__')[0]; mat = mat[2:] if mat.startswith('m_') else mat
    alias = re.sub(r'^(.*?)_([lr])$', r'\2_\1', m)                                                  # wrist_r -> r_wrist, kneepad_l -> l_kneepad
    for s in (mat, m, alias, m.replace('transb_', ''), (sm.obj or '').lower()):                       # the material's own name first: mesh M_Wrist_R uses material r_wrist
        if s and s not in stems: stems.append(s)
    for s in stems:
        for kd in kinds:
            if (s + kd + '.dds') in files:
                return os.path.join(d, files[s + kd + '.dds'])
    return None


# =============================================================================================== mesh builders
def pal_inverse(pm):
    inv = {}
    for slot, bone in enumerate(pm['palette'] or []): inv.setdefault(bone, slot)
    return inv


def enc_weights(ob, ow, inv, slots, two, fallback):
    n = len(ob); ob = ob[:, :slots]; ow = ow[:, :slots]
    lut = np.full(8192, fallback, int)
    for b, s in inv.items(): lut[b] = s
    empty = 65535 if two else 255
    idx = np.full((n, slots), empty, int); idx[:, :ow.shape[1]] = np.where(ow > 0, lut[ob], empty)
    wt = np.zeros((n, slots), '>f4'); wt[:, :ow.shape[1]] = np.where(ow > 0, ow, 0)
    rec = np.zeros((n, slots, 8), 'u1')
    if two: rec[:, :, 0] = idx >> 8; rec[:, :, 1] = idx & 255
    else: rec[:, :, 0] = idx
    rec[:, :, 4:8] = np.ascontiguousarray(wt).view('u1').reshape(n, slots, 4)
    return rec.tobytes()


def make_mesh(tpl, inv, pos, nrm, uv, ob, ow, tris, overrides=None, slots=None, color=None, tang=None,
              group=None, mesh_id=None, slot0=False):
    """New 2K19 mesh record built on a template mesh (same shader / parameters / flags)."""
    n = len(pos); slots = slots or tpl['slots']; w = list(tpl['w']); two = bool(w[41] & 0x80)
    vb = np.zeros((n, 28), 'u1'); vb[:, :24] = np.concatenate([pos, -nrm], 1).astype('>f4').view('u1').reshape(n, 24)
    vb[:, 24:28] = np.frombuffer(tpl['blocks'][0][24:28], 'u1') if color is None else np.array(color, 'u1')
    fb = inv.get(1, 0)
    if slot0:
        ob = np.zeros((n, 1), int); ow = np.ones((n, 1)); inv0 = {0: 0}; wb = enc_weights(ob, ow, inv0, slots, two, 0)
    else:
        ow2 = ow[:, :slots]; ow2 = ow2 / np.maximum(ow2.sum(1, keepdims=True), 1e-9)
        wb = enc_weights(ob, ow2, inv, slots, two, fb)
    if n > 65535: raise PortError('internal: a mesh part has %d vertices (limit 65535)' % n)
    c_, r_ = union_sphere(w, pos); w[42], w[43], w[44], w[45] = _i(c_[0]), _i(c_[1]), _i(c_[2]), _i(r_ * 1.02 + 0.01)
    if group is not None: w[24] = group
    if mesh_id is not None: w[30] = mesh_id; w[36] = 0
    ov = overrides or {}
    params = [(nm, t, struct.pack('>I', ov[nm]) if nm in ov else v) for nm, t, v in tpl['params']]
    return dict(w=w, n=n, slots=slots, blocks=[vb.tobytes()], wb=wb, ub=uv.astype('>f4').tobytes(),
                tb=b'\0' * (12 * n) if tang is None else tang.astype('>f4').tobytes(),
                strips=[(PRIM, stripify(tris))], params=params)


def hidden_mesh(tpl, inv):
    """3-vertex zero-area mesh: keeps a model/slot valid but draws nothing."""
    n = 3; pos = np.zeros((n, 3)) + np.array([0, -90., 0]); nrm = np.tile([0, 0, 1.], (n, 1))
    return make_mesh(tpl, inv, pos, nrm, np.zeros((n, 2)), np.ones((n, 1), int), np.ones((n, 1)),
                     np.array([[0, 1, 2]]), slots=tpl['slots'], slot0=True)


def tangents(pos, uv, tris):
    t = np.zeros_like(pos); p0, p1, p2 = pos[tris[:, 0]], pos[tris[:, 1]], pos[tris[:, 2]]
    u0, u1, u2 = uv[tris[:, 0]], uv[tris[:, 1]], uv[tris[:, 2]]
    e1, e2 = p1 - p0, p2 - p0; d1, d2 = u1 - u0, u2 - u0
    r = d1[:, 0] * d2[:, 1] - d2[:, 0] * d1[:, 1]; r = np.where(abs(r) < 1e-12, 1e-12, r)
    tt = (e1 * d2[:, 1:2] - e2 * d1[:, 1:2]) / r[:, None]
    for k in range(3): np.add.at(t, tris[:, k], tt)
    n = np.linalg.norm(t, axis=1, keepdims=True)
    return np.where(n > 1e-9, t / np.maximum(n, 1e-9), np.array([1., 0, 0]))


def mesh_params(x, p):
    w = p['w']; out = []
    for k in range(w[37]):
        pp = int.from_bytes(x[w[38] + 8 + 4 * k:w[38] + 12 + 4 * k], 'big') + 8
        typ = struct.unpack_from('>H', x, pp + 16)[0]
        out.append((x[pp:pp + 16].split(b'\0')[0].decode('latin1'), typ, struct.unpack_from('>i', x, pp + 20)[0]))
    return out


def sentinel_pad(x, pm):
    """texture indices the original models use beyond their table (AO / mask 'none' slots) must keep resolving to something harmless"""
    mx = pm['ntex'] - 1
    for p in pm['meshes']:
        for _, typ, v in mesh_params(x, p):
            if typ == 15 and pm['ntex'] <= v < pm['ntex'] + 64: mx = max(mx, v)
    return mx + 1 - pm['ntex']


def eye_tangents(nrm):
    """the 2K19 eye shader's tangent (parallax direction): horizontal, = normalize(cross(normal, up)); checked on two official packs"""
    t = np.stack([-nrm[:, 2], np.zeros(len(nrm)), nrm[:, 0]], 1); n = np.linalg.norm(t, axis=1, keepdims=True)
    return np.where(n > 1e-6, t / np.maximum(n, 1e-9), np.array([1., 0, 0]))


def src_arrays(sm):
    mc, k = sm.mcd, sm.k
    pos = mc.stream(k, 'POSITION').astype(float)
    nrm = mc.stream(k, 'NORMAL'); nrm = np.tile([0, 1., 0], (len(pos), 1)) if nrm is None else nrm.astype(float)
    uv = mc.stream(k, 'TEXCOORD'); uv = np.zeros((len(pos), 2)) if uv is None else uv[:, :2].astype(float)
    lod = [l for l in mc.lods[0] if l['mesh'] == k]
    if not lod: raise PortError('mesh %s has no LOD0 triangles' % sm.material)
    tri = lod[0]['tri']
    if mc.stream(k, 'NORMAL') is not None and len(tri):
        p0, p1, p2 = pos[tri[:, 0]], pos[tri[:, 1]], pos[tri[:, 2]]
        agree = float((((np.cross(p1 - p0, p2 - p0)) * nrm[tri].sum(1)).sum(1) > 0).mean())
        if agree < 0.4:                                    # a correctly wound mesh agrees with its normals ~100%; an inverted one would be culled from outside
            tri = tri[:, [0, 2, 1]]
            if not getattr(sm, 'flipped', False): _LOG('  note: %s had inverted triangle winding (%.0f%% agreement with its normals) - flipped' % (sm.material, agree * 100))
            sm.flipped = True
    if getattr(sm, 'sub', None) is not None: tri = tri[sm.sub]                                  # a piece cut out of a bigger mesh
    return pos, nrm, uv, tri[:, [1, 0, 2]]          # triangles in the order the 2K19 file stores them


# =============================================================================================== the port
def fit_skeleton(base, mod_bones, log=print):
    """Adopt the 2K26 skeleton's rest pose in the base pack. Every bone the two skeletons share (same name) is moved to the mod's world position in every model of the
    pack; all other bones keep their local offsets and simply follow their parents. The pack's own meshes are carried along (linear blend with their own skin weights),
    so they stay attached exactly as before. The files are patched in place: bone translations, vertex positions and culling spheres only.
    Replaces base.model entries with the fitted data and returns {member_index: bytes}."""
    from jboy19 import world_mats, euler_matrix
    W26 = world_mats(mod_bones); pos26 = {b['name']: W26[i][3, :3] for i, b in enumerate(mod_bones)}
    fitted = {}; moved_bones = 0; carried = 0; worst = (0.0, '')
    for mi, (x, pm) in list(base.model.items()):
        bones = pm['bones']; nb = len(bones); Wold = world_mats(bones); Wnew = [None] * nb; Tnew = np.zeros((nb, 3))
        for k, b in enumerate(bones):
            R = euler_matrix(b['E']); p = b['parent']
            if b['name'] in pos26:
                P = pos26[b['name']]; T = P if p < 0 else (P - Wnew[p][3, :3]) @ Wnew[p][:3, :3].T
            else:
                T = np.array(b['T'], float)
            M = np.eye(4); M[:3, :3] = R; M[3, :3] = T; Wnew[k] = M if p < 0 else M @ Wnew[p]; Tnew[k] = T
        shift = np.array([np.linalg.norm(Wnew[k][3, :3] - Wold[k][3, :3]) for k in range(nb)])
        if shift.max() < 1e-3: continue
        y = bytearray(x); bp = int.from_bytes(x[40:44], 'big') + 8
        for k in range(nb):
            if np.abs(Tnew[k] - np.array(bones[k]['T'])).max() > 1e-6: struct.pack_into('>fff', y, bp + 80 * k + 16, *Tnew[k])
        REL = np.array([np.linalg.inv(Wold[k]) @ Wnew[k] for k in range(nb)]); rot_dev = float(np.abs(REL[:, :3, :3] - np.eye(3)).max())
        for i, p in enumerate(pm['meshes']):
            n = p['n']
            if n <= 3: continue
            pos, nrm, uv, bone, wt = mesh_arrays(x, pm, i); ph = np.concatenate([pos, np.ones((n, 1))], 1); delta = np.zeros((n, 3)); dn = np.zeros((n, 3))
            for sl in range(wt.shape[1]):
                m_ = wt[:, sl] > 0
                if not m_.any(): continue
                b_ = bone[m_, sl]; delta[m_] += wt[m_, sl, None] * (np.einsum('ni,nij->nj', ph[m_], REL[b_])[:, :3] - pos[m_])
                if rot_dev > 1e-4: dn[m_] += wt[m_, sl, None] * (np.einsum('ni,nij->nj', nrm[m_], REL[b_][:, :3, :3]) - nrm[m_])
            if np.abs(delta).max() < 1e-6 and rot_dev <= 1e-4: continue
            w = p['w']; vp = w[26] + 8
            for kb in range(p['blocks']):
                blk = int.from_bytes(x[vp + 4 * kb:vp + 4 * kb + 4], 'big') + 8
                arr = np.frombuffer(y, dtype='>f4', count=7 * n, offset=blk).reshape(n, 7)
                arr[:, 0:3] = arr[:, 0:3] + delta
                if rot_dev > 1e-4:
                    nn = -arr[:, 3:6].astype(float) + dn; nn /= np.maximum(np.linalg.norm(nn, axis=1, keepdims=True), 1e-9); arr[:, 3:6] = -nn
            c_, r_ = union_sphere(w, pos + delta); d0 = pm['bas'] + 184 * i + 4 * 42
            struct.pack_into('>ffff', y, d0, c_[0], c_[1], c_[2], r_ * 1.02 + 0.01); carried += 1
        moved_bones += int((shift > 1e-3).sum()); j = int(shift.argmax())
        if shift[j] > worst[0]: worst = (float(shift[j]), bones[j]['name'])
        y = bytes(y); fitted[mi] = y; base.model[mi] = (y, read_jboy(y))
    if fitted: log('Skeleton: fitted %d models to the 2K26 skeleton - %d bone placements changed (largest move %.2f units at %s), %d of the pack\'s own meshes carried along' % (len(fitted), moved_bones, worst[0], worst[1], carried))
    else: log('Skeleton: already identical to the 2K26 skeleton - nothing to fit')
    return fitted


def run_port(base, mod, sel, opts, out_path, log=print, progress=lambda f, m='': None):
    """sel: list of dicts {sm: SrcMesh, role: str, feel: 'cloth'|'leather'} (only the ones to use)."""
    global _LOG
    _LOG = log
    t0 = time.time(); warnings = []
    def warn(msg): warnings.append(msg); log('  WARNING: ' + msg)
    prefix = re.sub(r'[^a-z0-9]', '', str(opts.get('prefix', 'fb')).lower())[:3] or 'fb'
    norm_target = float(opts.get('normal_target', 18)) or None
    gear_dim, body_dim = int(opts.get('gear_tex', 2048)), int(opts.get('body_tex', 4096))
    sel = [s for s in sel if s['role'] != 'skip']
    if not sel: raise PortError('Nothing selected: tick at least one mesh and give it a role.')

    import copy
    base = copy.copy(base); base.model = dict(base.model)         # never modify the caller's scan
    fitted = {}
    if opts.get('fit_skeleton', True) and sel:
        base_mcds = [m_.mcd for m_ in mod.meshes if m_.kind == 'base']                 # the character's own skeleton is the base model's (attire files carry a slightly different copy)
        mc_sk = base_mcds[0] if base_mcds else max((s_['sm'].mcd for s_ in sel), key=lambda mc: len(mc.bones))
        progress(0.01, 'Fitting the skeleton'); fitted = fit_skeleton(base, mc_sk.bones, log)
    # ---- reference data from the base pack (its own skeleton + skinned head/body) ---------------------------
    progress(0.02, 'Reading base pack')
    xb, mb = base.model[base.base_i]
    names19 = [b['name'] for b in mb['bones']]
    ref_idx = [i for i, p in enumerate(mb['meshes']) if p['group'].lower() in ('m_head', 'm_body')]
    refs = [mesh_arrays(xb, mb, i) for i in ref_idx]
    ref = (np.vstack([r[0] for r in refs]), np.vstack([r[3] for r in refs]), np.vstack([r[4] for r in refs]))
    log('Base pack: %d bones, reference skin from %d meshes' % (len(names19), len(ref_idx)))
    from jboy19 import world_mats
    W19 = world_mats(mb['bones']); pos19 = {b['name']: W19[i][3, :3] for i, b in enumerate(mb['bones'])}
    seen = set()
    for s_ in sel:
        mc = s_['sm'].mcd
        if id(mc) in seen: continue
        seen.add(id(mc)); W26 = world_mats(mc.bones); d_ = []
        for i, b in enumerate(mc.bones):
            if b['name'] in pos19 and b['name'].startswith('J_'): d_.append((float(np.linalg.norm(W26[i][3, :3] - pos19[b['name']])), b['name']))
        if d_:
            mean_ = float(np.mean([x for x, _ in d_])); mx = max(d_)
            log('Skeleton check (%s): %d shared joints, average offset %.2f units, largest %.2f at %s' % (os.path.basename(s_['sm'].path), len(d_), mean_, mx[0], mx[1]))
            if mean_ > 1.0: warn('the mod\'s skeleton proportions differ from the base pack (average joint offset %.1f units). The ported meshes keep the mod\'s proportions, '
                                 'so they can look stretched or intersect when animated; porting onto a base wrestler of a similar build works best.' % mean_)

    # ---- textures ---------------------------------------------------------------------------------------------
    tex_mode = 'embedded'; tpack = None; tabs = []              # tabs: one entry per texture member {i, head12, T, tags}
    def load_tabs(members, idx):
        out = []
        for i in idx:
            h12, TT, tg = TX.parse_table(inflate(members[i]), True); out.append(dict(i=i, head12=h12, T=TT, tags=tg))
        return out
    if base.tex_idx:
        tabs = load_tabs(base.members, base.tex_idx)
        if len(tabs) > 1: log('Pack has %d texture members; new textures go into the first one (member %d)' % (len(tabs), tabs[0]['i']))
    elif opts.get('tex_pack'):
        tp_orig, tp_members = read_pac(opts['tex_pack'])
        tidx = [i for i, m in enumerate(tp_members) if TX.is_texture_member(inflate(m))]
        if not tidx: raise PortError('The texture pack you chose has no texture table either.')
        tabs = load_tabs(tp_members, tidx); tex_mode = 'external'; tpack = (tp_orig, tp_members)
        log('Textures go into the separate texture pack %s' % os.path.basename(opts['tex_pack']))
    else:
        tabs = [dict(i=None, head12=b'\x00\x01\x00\x00\x00\x00\x00\x00\x10\x00\x00\x00', T=[], tags={})]; tex_mode = 'export'
        warn('this pack has no texture table and no texture pack was given: converted textures will be exported as DDS files instead')
    T = [t for tab in tabs for t in tab['T']]; tex_old = dict(T)
    used_names = set(tex_old); new_tex = {}; cache = {}
    def tname(stem, suf=''):
        core = re.sub(r'[^a-z0-9]', '', stem.lower()) or 'x'; room = max(1, 15 - len(prefix) - 1 - len(suf))
        nm = '%s_%s%s' % (prefix, core[:room], suf); k = 2
        while nm in used_names:
            nm = '%s_%s%d%s' % (prefix, core[:max(1, room - 1)], k, suf); k += 1
        used_names.add(nm); return nm
    def special(name, rgb):
        full = '%s_%s' % (prefix, name)
        if full not in new_tex: new_tex[full] = TX.solid(rgb); used_names.add(full)
        return full
    def tex_color(sm, maxdim, prefer=None):
        path = find_texture(sm, COLOR_KINDS)
        if not path: return None
        key = ('c', path, maxdim, prefer)
        if key not in cache:
            nm = tname(os.path.basename(path).rsplit('.', 1)[0].replace('_color', '')); new_tex[nm] = TX.color_2k19(open(path, 'rb').read(), maxdim, prefer); cache[key] = nm
            log('    texture %-14s <- %s' % (nm, os.path.basename(path)))
        return cache[key]
    def tex_normal(sm, maxdim, target):
        path = find_texture(sm, NORMAL_KINDS)
        if not path: return None
        key = ('n', path, maxdim, target)
        if key not in cache:
            nm = tname(os.path.basename(path).rsplit('.', 1)[0].replace('_nrm', ''), '_n')
            data, st = TX.normal_2k19(open(path, 'rb').read(), maxdim, False, target); new_tex[nm] = data; cache[key] = nm
            log('    texture %-14s <- %s%s' % (nm, os.path.basename(path), ('  (strength x%.2f)' % st) if st < 0.99 else ''))
        return cache[key]
    white = special('white', (255, 255, 255)); flatn = special('flatn', (128, 128, 255))

    def weights(sm):
        key = ('w', id(sm))
        if key not in cache:
            mc, k = sm.mcd, sm.k; pos = src_arrays(sm)[0]; mbk = mc.meshes[k]
            ob, ow, *_ = transfer_mesh(pos, mbk['sb'], mbk['sw'], mc.bones, names19, ref, slots=7)
            cache[key] = (ob, ow)
        return cache[key]

    def check(sm):
        if sm.n > 65535: raise PortError('%s has %d vertices; 2K19 meshes are limited to 65535' % (sm.material, sm.n))

    split_limit = int(min(max(int(opts.get('split_limit', SPLIT_LIMIT)), 1000), 65535))      # only meshes with MORE vertices than this are cut
    use_base_hair = bool(opts.get('use_base_hair', True)); use_base_beard = bool(opts.get('use_base_beard', True))
    hair_sel = [s for s in sel if s['role'] == 'hair']; beard_sel = [s for s in sel if s['role'] == 'beard']

    hair_gamma = float(opts.get('hair_gamma', 2.2)); hair_thick = int(opts.get('hair_thicken', 1))
    def to_display(c):
        """2K26 vertex paint is linear light; 2K19 colour textures are display (sRGB-like) values"""
        c = np.asarray(c, float)[..., :3] / 255.0
        return np.clip(255.0 * np.power(c, 1.0 / max(hair_gamma, 0.1)), 0, 255)

    def hair_rgb(sm):
        """hair colour: the user's choice, else the median of the mod's vertex colours (2K26 stores hair colour there)"""
        c = opts.get('hair_color')
        if c: return tuple(int(v) for v in c)
        try:
            col = [st['a'] for st in sm.mcd.meshes[sm.k]['streams'] if st['sem'] == 'COLOR'][0]
            return tuple(int(v) for v in to_display(np.median(col[:, :3], axis=0)))
        except Exception:
            return (30, 22, 18)

    def card_textures(sm, tlist):
        """hair / beard cards: flat colour texture + packed flow/strand-mask texture, returned as overrides for the template's parameters"""
        ov = {}
        user_rgb = opts.get('hair_color'); paint = None
        if not user_rgb:
            pl = [st['a'] for st in sm.mcd.meshes[sm.k]['streams'] if st['sem'] == 'COLOR']
            if pl and len(np.unique(pl[0][:, :3], axis=0)) > 1: paint = pl[0]
        if paint is not None:                                   # the mod's per-vertex hair paint, baked into the colour texture through the UVs
            key = ('hbake', sm.path, sm.material)
            if key not in cache:
                _, _, uv_, tri_ = src_arrays(sm); nm = tname(sm.material.lower().replace('m_', ''))
                img = TX.bake_vertex_colors(uv_, tri_[:, [1, 0, 2]], to_display(paint), 1024)
                new_tex[nm] = TX.encode_mips(Image.fromarray(img, 'RGB'), 'DXT1'); cache[key] = nm
                log('    texture %-14s <- vertex paint baked into 1024x1024 (%d distinct colours, gamma %.1f: median %s -> %s)' % (nm, len(np.unique(paint[:, :3], axis=0)), hair_gamma, tuple(int(v) for v in np.median(paint[:, :3], axis=0)), tuple(int(v) for v in to_display(np.median(paint[:, :3], axis=0)))))
            ov['g_mDiffusePrm'] = addtex(tlist, cache[key])
        else:
            ctex = None if user_rgb else tex_color(sm, gear_dim)
            if ctex: ov['g_mDiffusePrm'] = addtex(tlist, ctex)
            else:
                rgb = hair_rgb(sm); key = ('hc', sm.path, sm.material, rgb)
                if key not in cache:
                    nm = tname(sm.material.lower().replace('m_', '')); new_tex[nm] = TX.solid(rgb); cache[key] = nm
                    log('    texture %-14s <- flat colour %s' % (nm, rgb))
                ov['g_mDiffusePrm'] = addtex(tlist, cache[key])
        fp, rp, mp = find_texture(sm, FLOW_KINDS), find_texture(sm, RAI_KINDS), find_texture(sm, MASK_KINDS)
        if fp or rp or mp:
            key = ('hn', fp, rp, mp)
            if key not in cache:
                nm = tname(sm.material.lower().replace('m_', ''), '_n')
                rd = lambda p: open(p, 'rb').read() if p else None
                new_tex[nm], sz = TX.hair_packed(rd(fp), rd(rp), gear_dim, rd(mp), hair_thick); cache[key] = nm
                log('    texture %-14s <- %s (%dx%d)' % (nm, ' + '.join(os.path.basename(p) for p in (fp, rp, mp) if p), sz[0], sz[1]))
            ov['g_mTNmlMapPrm'] = addtex(tlist, cache[key])
        else:
            warn('%s: no *_flow / *_rai textures found, the strand mask is missing (the hair will look like solid cards)' % sm.material)
        return ov

    def card_mesh(sm, tpl, inv_, tlist, ob=None, ow=None, head_id=None, mesh_id=None, group=None):
        """hair / beard cards -> list of 2K19 meshes (cut into parts when over the vertex limit)"""
        pos, nrm, uv, tri = src_arrays(sm); n = len(pos)
        tg = [st['a'] for st in sm.mcd.meshes[sm.k]['streams'] if st['sem'] == 'TANGENT']
        tang = (tg[0][:, :3].astype(float) / np.maximum(np.linalg.norm(tg[0][:, :3].astype(float), axis=1, keepdims=True), 1e-9)) if tg else tangents(pos, uv, tri)
        if ob is None: ob = np.full((n, 1), head_id if head_id is not None else 0); ow = np.ones((n, 1))
        ov = card_textures(sm, tlist); parts = split_parts(pos, tri, split_limit)
        if len(parts) > 1: log('    %s has %d vertices (more than %d): cut into %d parts' % (sm.material, n, split_limit, len(parts)))
        return [make_mesh(tpl, inv_, pos[u], nrm[u], uv[u], ob[u], ow[u], lt, ov, tang=tang[u], mesh_id=None if mesh_id is None else mesh_id + k, group=group)
                for k, (u, lt) in enumerate(parts)]

    new_model = {}                                              # member index -> new JBOY bytes
    replaced_groups = set()
    gear_sel = [s for s in sel if s['role'].startswith('gear_')]
    gear_target = opts.get('gear_target')
    if gear_sel:
        valid = list(base.gear) + ([base.base_i] if base.attire_in_base() else [])
        if not valid: raise PortError('The base pack has no gear model and no attire meshes inside its base model, so there is nowhere to put the attire.')
        if gear_target not in valid: gear_target = valid[0]

    def gear_pieces(tpl, invg, tg, gl, force_group=None, id0=0):
        """turn the selected gear meshes into 2K19 mesh records (kneepads/wrists split left/right)"""
        out = []
        for s in gear_sel:
            sm = s['sm']; pos, nrm, uv, tri = src_arrays(sm); ob, ow = weights(sm)
            c = tex_color(sm, gear_dim); n_ = tex_normal(sm, gear_dim, norm_target)
            mr = special('mr_' + s.get('feel', 'cloth'), FEEL_MR[s.get('feel', 'cloth')])
            ov = {'g_mDiffusePrm': addtex(tg, c or white), 'g_mTNmlMapPrm': addtex(tg, n_ or flatn), 'g_mMetRouMapPrm': addtex(tg, mr)}
            g = GEAR_GROUP[s['role']]
            names = [g] if isinstance(g, str) else list(g)
            if force_group: names = [force_group] * len(names); g = force_group if isinstance(g, str) else (force_group, force_group)
            for nm_ in names:
                if nm_.lower() not in gl: warn('gear model has no group %s; using M_Body' % nm_)
            if isinstance(g, str): parts = [(g, np.ones(len(pos), bool))]
            else: parts = [(g[0], pos[:, 0] >= 0), (g[1], pos[:, 0] < 0)]
            for gname, mask in parts:
                if not mask.any(): continue
                rm = -np.ones(len(pos), int); rm[mask] = np.arange(mask.sum()); t = rm[tri[mask[tri].all(1)]]
                if not len(t): continue
                used = np.unique(t); r2 = -np.ones(mask.sum(), int); r2[used] = np.arange(len(used)); sel_v = np.where(mask)[0][used]
                gi = gl.get(gname.lower(), gl.get('m_body', 0)); parts = split_parts(pos[sel_v], r2[t], split_limit)
                if len(parts) > 1: log('    %s has %d vertices (more than %d): cut into %d parts' % (sm.material, len(sel_v), split_limit, len(parts)))
                for u, lt in parts:
                    v_ = sel_v[u]; out.append(make_mesh(tpl, invg, pos[v_], nrm[v_], uv[v_], ob[v_], ow[v_], lt, ov, group=gi, mesh_id=id0 + len(out)))
            log('  %-14s -> %s (%d verts)' % (sm.material, ', '.join(dict.fromkeys(names)), sm.n))
        return out
    # ================================================================== base model
    progress(0.10, 'Base model')
    inv = pal_inverse(mb); tb = list(mb['tex']); tb += [white] * sentinel_pad(xb, mb)
    def addtex(lst, nm):
        if nm not in lst: lst.append(nm)
        return lst.index(nm)
    metas = [raw_mesh(xb, mb, i) for i in range(mb['count'])]
    def gidx_of(role):
        return [i for i, p in enumerate(mb['meshes']) if p['group'].lower() in BASE_GROUPS[role]]
    by_role = {}
    for s in sel: by_role.setdefault(s['role'], []).append(s)
    changed_base = False
    extras = []; head_parts = []
    for role in ('head', 'body'):
        if role not in by_role: continue
        gi = gidx_of(role)
        if not gi: warn('base pack has no %s mesh; %s skipped' % (role, by_role[role][0]['sm'].material)); continue
        group_sel = sorted(by_role[role], key=lambda s_: -s_['sm'].n)          # the biggest mesh takes the template slot, the others become extra meshes
        if len(group_sel) > 1: log('%d meshes selected as %s: %s' % (len(group_sel), role, ', '.join('%s (%d verts)' % (s_['sm'].material, s_['sm'].n) for s_ in group_sel)))
        tpl0 = metas[gi[0]]; primary_ov = None; next_id = max([m_['w'][30] for m_ in metas] + [0]) + 1
        for si, s_ in enumerate(group_sel):
            sm = s_['sm']; log(('Replacing %s with %s (%d verts)' if si == 0 else 'Adding %s mesh %s (%d verts)') % (role, sm.material, sm.n))
            pos, nrm, uv, tri = src_arrays(sm); ob, ow = weights(sm)
            if role == 'head': head_parts.append((pos, ob, ow))
            elif head_parts:                                     # head and body overlap at the neck/collar: make the overlap skin identically so no cracks open
                hp_ = np.vstack([h[0] for h in head_parts]); hob = np.vstack([h[1] for h in head_parts]); how = np.vstack([h[2] for h in head_parts])
                d_, ix_ = cKDTree(hp_).query(pos); t_ = np.clip(1.0 - (d_ - 0.02) / 0.23, 0.0, 1.0)
                if (t_ > 0).any():
                    allb = np.concatenate([ob, hob[ix_]], 1); allw = np.concatenate([ow * (1 - t_)[:, None], how[ix_] * t_[:, None]], 1); ob, ow = topk(allb, allw, 7)
                    log('  neck seam: %d body vertices within 0.25 units of the head now skin like the head (%d identical)' % ((t_ > 0).sum(), (t_ >= 0.999).sum()))
            dim = body_dim if role == 'body' else gear_dim; ov = {}
            c = tex_color(sm, dim); n_ = tex_normal(sm, dim, None)
            if c: ov['g_mDiffusePrm'] = addtex(tb, c)
            if n_: ov['g_mTNmlMapPrm'] = addtex(tb, n_)
            if primary_ov is None: primary_ov = dict(ov)
            else:
                for k_, v_ in primary_ov.items(): ov.setdefault(k_, v_)           # a part without its own texture shares the main mesh's
            parts = split_parts(pos, tri, split_limit)
            if len(parts) > 1: log('  %s has %d vertices (more than %d): cut into %d parts' % (sm.material, sm.n, split_limit, len(parts)))
            for k, (u, lt) in enumerate(parts):
                if si == 0 and k == 0: metas[gi[0]] = make_mesh(tpl0, inv, pos[u], nrm[u], uv[u], ob[u], ow[u], lt, ov)
                else:
                    extras.append(make_mesh(tpl0, inv, pos[u], nrm[u], uv[u], ob[u], ow[u], lt, ov, mesh_id=next_id)); next_id += 1
        replaced_groups.add(mb['meshes'][gi[0]]['group'].lower()); changed_base = True
    metas += extras
    if 'eyes' in by_role:
        gi = gidx_of('eyes')
        if not gi: warn('base pack has no eye meshes; eyes skipped')
        else:
            parts = [src_arrays(s['sm']) + weights(s['sm']) for s in by_role['eyes']]
            for s in by_role['eyes']: check(s['sm'])
            off = np.cumsum([0] + [len(p[0]) for p in parts])
            pos = np.vstack([p[0] for p in parts]); nrm = np.vstack([p[1] for p in parts]); uv = np.vstack([p[2] for p in parts])
            tri = np.vstack([p[3] + o for p, o in zip(parts, off)]); ob = np.vstack([p[4] for p in parts]); ow = np.vstack([p[5] for p in parts])
            c = tex_color(by_role['eyes'][0]['sm'], gear_dim); ov = {'g_mDiffusePrm': addtex(tb, c)} if c else {}
            log('Replacing eyes with %s (%d verts)' % (by_role['eyes'][0]['sm'].material, len(pos)))
            zx = [mesh_arrays(xb, mb, i)[0][:, 0].mean() for i in gi]
            for ti, zxi in zip(gi, zx):
                mask = (pos[:, 0] > 0) if (zxi > 0) else (pos[:, 0] <= 0)
                if len(gi) == 1: mask = np.ones(len(pos), bool)
                if not mask.any(): continue
                rm = -np.ones(len(pos), int); rm[mask] = np.arange(mask.sum()); tt = rm[tri[mask[tri].all(1)]]
                zb_, zw_ = mesh_arrays(xb, mb, ti)[3:5]; eye_bone = int(np.bincount(zb_[zw_ > 0].ravel()).argmax())       # the bone the base pack's own eye uses
                ob_e = np.full((int(mask.sum()), 1), eye_bone); ow_e = np.ones((int(mask.sum()), 1))
                metas[ti] = make_mesh(metas[ti], inv, pos[mask], nrm[mask], uv[mask], ob_e, ow_e, tt, ov, slots=1,
                                      color=(255, 255, 255, 255), tang=eye_tangents(nrm[mask]))
            replaced_groups.add('m_eye'); changed_base = True
    mouth_extra = []
    for role in ('mouthbag', 'teeth', 'tongue'):
        if role not in by_role: continue
        gi = gidx_of(role)
        if not gi: warn('base pack has no %s mesh; skipped' % role); continue
        rpos, _, ruv, _, _ = mesh_arrays(xb, mb, gi[0]); tpl_m = metas[gi[0]]
        for si, s_ in enumerate(sorted(by_role[role], key=lambda s_: -s_['sm'].n)):
            sm = s_['sm']; check(sm); pos, nrm, uv, tri = src_arrays(sm); ob, ow = weights(sm)
            _, ix = cKDTree(rpos).query(pos)                     # UVs from the nearest 2K19 vertex (shared mouth atlas)
            log('%s %s with %s (%d verts%s)' % ('Replacing' if si == 0 else 'Adding to', role, sm.material, sm.n, ', was %d' % tpl_m['n'] if si == 0 else ''))
            piece = make_mesh(tpl_m, inv, pos, nrm, ruv[ix], ob, ow, tri, slots=tpl_m['slots'], mesh_id=None if si == 0 else max([m_['w'][30] for m_ in metas + mouth_extra] + [0]) + 1)
            if si == 0: metas[gi[0]] = piece
            else: mouth_extra.append(piece)
        replaced_groups.add(mb['meshes'][gi[0]]['group'].lower()); changed_base = True
    metas += mouth_extra
    if changed_base and opts.get('hide_overlay', True) and 'eyes' in by_role:
        for i, p in enumerate(mb['meshes']):
            if p['group'].lower().startswith('m_transb_eyesh'):
                metas[i] = hidden_mesh(metas[i], inv); log('Hiding the base eye-overlay mesh (%s)' % p['group']); replaced_groups.add(p['group'].lower())
    beard_for_hair_model = []
    lh = [i for i, p in enumerate(mb['meshes']) if p['group'].lower() == 'm_lowhead']
    if beard_sel:
        if lh:
            sm = beard_sel[0]['sm']; head_i = gidx_of('head')
            hr = [mesh_arrays(xb, mb, i) for i in head_i]
            hp_, hb_, hw_ = np.vstack([r[0] for r in hr]), np.vstack([r[3] for r in hr]), np.vstack([r[4] for r in hr])
            pos_ = src_arrays(sm)[0]; B_, W_, _ = surface_weights(pos_, hp_, hb_, hw_); ob_, ow_ = topk(B_, W_, 7)       # beard follows the jaw like the base head
            tpl_b = metas[lh[0]]; log('Beard: %s (%d verts) -> %s of the base model' % (sm.material, sm.n, 'added next to the base beard' if use_base_beard else 'replaces the base beard'))
            pieces = card_mesh(sm, tpl_b, inv, tb, ob=ob_, ow=ow_, mesh_id=max([m_['w'][30] for m_ in metas] + [0]) + 1)
            if use_base_beard: metas.extend(pieces)
            else: metas[lh[0]] = pieces[0]; metas.extend(pieces[1:])
            replaced_groups.add('m_lowhead'); changed_base = True
        else:
            beard_for_hair_model = beard_sel
            log('Beard: the base model has no beard mesh, so it goes into the hair model')
    elif not use_base_beard and lh:
        for i in lh: metas[i] = hidden_mesh(metas[i], inv)
        log('Removing the base pack\'s beard'); changed_base = True; replaced_groups.add('m_lowhead')
    if gear_sel and gear_target == base.base_i:
        att = base.attire_in_base(); agroups = [mb['meshes'][i]['group'] for i in att]
        tpl_i = next((i for i in att if mb['meshes'][i]['shader'] == 'yCS_gear'), att[0]); tpl = metas[tpl_i]
        force = agroups[0] if len(set(agroups)) == 1 else None
        kept = [m_ for i, m_ in enumerate(metas) if i not in att]
        glb = {g.lower(): i for i, g in enumerate(mb['groups'])}
        log('Building attire INSIDE the base model: removing its %d old attire meshes, adding %d pieces%s' % (len(att), len(gear_sel), ' (all in group %s, like the pack\'s own attire)' % force if force else ''))
        pieces = gear_pieces(tpl, inv, tb, glb, force_group=force, id0=max([m_['w'][30] for m_ in kept] + [0]) + 1)
        metas = kept + pieces; changed_base = True; replaced_groups |= {g.lower() for g in agroups}
    if changed_base:
        m2 = dict(mb); m2['tex_out'] = tb; new_model[base.base_i] = build(m2, xb, metas)

    # ================================================================== hair models
    progress(0.40, 'Hair')
    want_hair_edit = bool(hair_sel or beard_for_hair_model or not use_base_hair)
    if (hair_sel or beard_for_hair_model) and not base.hair_models:
        warn('the base pack has no hair model to put the hair / beard into; skipped')
    elif want_hair_edit and base.hair_models:
        target = opts.get('hair_target')
        if target not in base.hair_models:
            target = min(base.hair_models, key=lambda i: base.model[i][1]['nbones'])          # the simplest rig takes the static hair
        for hi in base.hair_models:
            xh, mh = base.model[hi]; invh = pal_inverse(mh); th = list(mh['tex']) + [white] * sentinel_pad(xh, mh)
            mh_metas = [raw_mesh(xh, mh, i) for i in range(mh['count'])]; is_hair = [p['group'].lower() == 'm_hair' for p in mh['meshes']]
            names_h = [b['name'] for b in mh['bones']]; head_id = names_h.index('J_Head') if 'J_Head' in names_h else 0
            tpl_h = mh_metas[is_hair.index(True)] if any(is_hair) else mh_metas[0]; changed = False
            if not use_base_hair:
                for i, f in enumerate(is_hair):
                    if f: mh_metas[i] = hidden_mesh(mh_metas[i], invh); changed = True
                log('Removing the base hair in model #%d' % hi)
            if hi == target:
                for s_ in hair_sel + beard_for_hair_model:
                    mh_metas.extend(card_mesh(s_['sm'], tpl_h, invh, th, head_id=head_id, mesh_id=max([m_['w'][30] for m_ in mh_metas] + [0]) + 1))
                    log('%s: %s (%d verts) -> hair model #%d' % ('Hair' if s_['role'] == 'hair' else 'Beard', s_['sm'].material, s_['sm'].n, hi)); changed = True
            if changed:
                m2 = dict(mh); m2['tex_out'] = th; new_model[hi] = build(m2, xh, mh_metas); replaced_groups |= {p['group'].lower() for p in mh['meshes']}

    # ================================================================== eyelash model
    progress(0.45, 'Eyelashes')
    if 'eyelash' in by_role:
        if base.lash_i is None: warn('base pack has no eyelash model; eyelashes skipped')
        else:
            xl, ml = base.model[base.lash_i]; invl = pal_inverse(ml)
            tl = list(ml['tex']) + [white] * sentinel_pad(xl, ml)
            tpl = raw_mesh(xl, ml, 0); old_diff = [v for nm_, t, v in mesh_params(xl, ml['meshes'][0]) if nm_ == 'g_mDiffusePrm']
            prefer = None
            if old_diff and 0 <= old_diff[0] < ml['ntex'] and ml['tex'][old_diff[0]] in tex_old:
                prefer = tex_old[ml['tex'][old_diff[0]]][84:88].decode('latin1')
            lash_meshes = []
            for sm in [s_['sm'] for s_ in sorted(by_role['eyelash'], key=lambda s_: -s_['sm'].n)]:
                check(sm); pos, nrm, uv, tri = src_arrays(sm); c = tex_color(sm, gear_dim, prefer)
                log('%s eyelashes with %s (%d verts)' % ('Replacing' if not lash_meshes else 'Adding', sm.material, sm.n))
                lash_meshes.append(make_mesh(tpl, invl, pos, nrm, uv, None, None, tri, {'g_mDiffusePrm': addtex(tl, c)} if c else {}, slots=1, slot0=True,
                                             mesh_id=None if not lash_meshes else len(lash_meshes)))
            m2 = dict(ml); m2['tex_out'] = tl; new_model[base.lash_i] = build(m2, xl, lash_meshes)

    # ================================================================== gear
    progress(0.55, 'Gear')
    if gear_sel and gear_target != base.base_i:
        xg, mg = base.model[gear_target]; invg = pal_inverse(mg); tg = list(mg['tex']) + [white] * sentinel_pad(xg, mg)
        gl = {g.lower(): i for i, g in enumerate(mg['groups'])}
        tpl_i = next((i for i, p in enumerate(mg['meshes']) if p['shader'] == 'yCS_gear'), 0); tpl = raw_mesh(xg, mg, tpl_i)
        log('Building attire in gear model #%d from %d pieces' % (gear_target, len(gear_sel)))
        meshes = gear_pieces(tpl, invg, tg, gl)
        m2 = dict(mg); m2['tex_out'] = tg; new_model[gear_target] = build(m2, xg, meshes)
        replaced_groups |= {p['group'].lower() for p in mg['meshes']}
    if gear_sel:
        for gj in base.gear:
            if gj != gear_target and opts.get('clear_other_gear', True):
                xo, mo = base.model[gj]; log('Emptying the base pack\'s other gear model #%d' % gj)
                new_model[gj] = build(mo, xo, [hidden_mesh(raw_mesh(xo, mo, 0), pal_inverse(mo))])
                replaced_groups |= {p['group'].lower() for p in mo['meshes']}

    # ================================================================== index-range tables tied to replaced meshes
    progress(0.75, 'Tables')
    new_members = {}
    for ti in base.tables:
        tb_ = inflate(base.members[ti]); nm_ = tb_[20:36].split(b'\0')[0].decode('latin1')
        if nm_.lower() in replaced_groups:
            slen = None
            for mi, blob in new_model.items():
                pm = read_jboy(blob)
                for i, p in enumerate(pm['meshes']):
                    if p['group'].lower() == nm_.lower():
                        slen = len(raw_mesh(blob, pm, i)['strips'][0][1]); break
                if slen: break
            if slen:
                log('Neutralising the %s index-range table (it was made for the old mesh order)' % nm_)
                new_members[ti] = hide_table(tb_, [(slen - 1, slen - 1)])

    # ================================================================== texture member
    progress(0.82, 'Textures')
    final = {}
    for i, (b, pm) in base.model.items(): final[i] = (new_model[i], None) if i in new_model else (b, pm)
    used = set()
    for i, (b, pm) in final.items():
        pm = read_jboy(b) if pm is None else pm
        for p in pm['meshes']: used |= set(t for t in p['textures'].values())
    added = [(n, b) for n, b in new_tex.items() if n in used]          # helper textures (white, flat normal, roughness) only if something uses them
    dropped = []
    for ti, tab in enumerate(tabs):
        if tex_mode == 'embedded' and opts.get('drop_unused', True):
            kept = [(n, b) for n, b in tab['T'] if n in used]
            if not kept and tab['T']: kept = tab['T'][:1]                # never leave a texture member empty
            dropped += [(n, b) for n, b in tab['T'] if n not in {k for k, _ in kept}]
        else:
            kept = list(tab['T'])
        tab['keep'] = kept + (added if ti == 0 else [])
    if dropped: log('Dropping %d textures nothing uses any more (%.1f MB)' % (len(dropped), sum(len(b) for _, b in dropped) / 1e6))
    if tex_mode == 'embedded':
        for tab in tabs: new_members[tab['i']] = TX.build_table(tab['head12'], tab['keep'], tab['tags'])
    keep = tabs[0]['keep']

    # ================================================================== write
    progress(0.90, 'Writing pack')
    out = []
    for i, m in enumerate(base.members):
        if i in new_model: out.append(dict(id=m['id'], data=new_model[i], raw=m.get('raw')))
        elif i in new_members: out.append(dict(id=m['id'], data=new_members[i], raw=m.get('raw')))
        elif i in fitted: out.append(dict(id=m['id'], data=fitted[i], raw=m.get('raw')))
        else: out.append(dict(id=m['id'], comp=m['comp']))
    pac = write_pac(base.orig, out)
    with open(out_path, 'wb') as f: f.write(pac)
    if tex_mode == 'external':
        tp_orig, tp_members = tpack; byi = {tab['i']: tab for tab in tabs}
        tout = [dict(id=m['id'], data=TX.build_table(byi[i]['head12'], byi[i]['keep'], byi[i]['tags']), raw=m.get('raw')) if i in byi else dict(id=m['id'], comp=m['comp']) for i, m in enumerate(tp_members)]
        tpath = opts.get('tex_out') or (os.path.splitext(out_path)[0] + '_tex.pac')
        with open(tpath, 'wb') as f: f.write(write_pac(tp_orig, tout))
        log('Wrote texture pack %s - install it together with the main pack' % tpath)
    elif tex_mode == 'export':
        tdir = os.path.splitext(out_path)[0] + '_textures'; os.makedirs(tdir, exist_ok=True)
        for n, b in added:
            with open(os.path.join(tdir, n + '.dds'), 'wb') as f: f.write(b)
        log('Exported %d converted textures to %s' % (len(added), tdir))
    # verify by reading the result back
    d2, mem2 = read_pac(out_path)
    for i, m in enumerate(mem2):
        b = inflate(m)
        if b[:4] == b'JBOY': read_jboy(b)
        elif TX.is_texture_member(b):
            _, TT = TX.parse_table(b)
            for n, bb in TT:
                try: TX.decode(bb)
                except Exception as e: warn('texture %s does not decode (%s)' % (n, e))
    progress(1.0, 'Done')
    log('Wrote %s (%.1f MB) in %.0f s' % (out_path, len(pac) / 1e6, time.time() - t0))
    return dict(path=out_path, size=len(pac), warnings=warnings)


def hide_table(old, ranges):
    """rewrite an 'M_xxx' index-range member with a new list of (start,end) pairs (sizes in the 3 nested headers updated)"""
    N = len(ranges); total = 0x78 + 8 * N; b = bytearray(old[:0x78]); b[0x74:0x78] = struct.pack('<I', N)
    struct.pack_into('<I', b, 0x10, total - 12); struct.pack_into('<I', b, 0x5c, total - 88); struct.pack_into('<I', b, 0x6c, total - 104)
    for s_, e_ in ranges: b += struct.pack('<II', s_, e_)
    return bytes(b)


def default_selection(mod):
    return [dict(sm=sm, role=sm.role, feel=sm.feel) for sm in mod.meshes if sm.include]


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Port a WWE 2K26 mod onto a WWE 2K19 pack (command line)')
    ap.add_argument('--base', required=True); ap.add_argument('--mod', required=True); ap.add_argument('--out')
    ap.add_argument('--list', action='store_true', help='only list the meshes found'); ap.add_argument('--prefix', default='fb')
    a = ap.parse_args()
    bp = BasePac(a.base); print('\n'.join(bp.summary()))
    ms = ModSource(a.mod)
    for i, sm in enumerate(ms.meshes): print('%2d  %-6s %-34s %-18s %6d verts  -> %s' % (i, sm.kind, sm.rel[-34:], sm.material, sm.n, sm.role))
    if not a.list:
        run_port(bp, ms, default_selection(ms), dict(prefix=a.prefix), a.out or (os.path.splitext(a.base)[0] + '_ported.pac'))
