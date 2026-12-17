"""WWE 2K19 (and later 2K20-2K22 style) character packs as the SOURCE of a 2K14 port.
The 2K19 .pac is opened with EmpireK19's own reader (k19pac.py = EmpireK19 core/pac19.py, jboy2k.py = its readers/jboy_2k.py, which decodes the JBOY models),
unpacked into a folder that looks like a 2K26 mod (BaseModel/ + one folder per attire, each with Textures/*.dds) and read back through Mcd19, a drop-in for mcd26.Mcd,
so the rest of the porter (skeleton fit, retarget, texture atlas, hair, budget ...) needs no change."""
import os, re, json, struct, zipfile, hashlib, tempfile
import numpy as np
import k19pac, jboy2k
from jboy19 import read_jboy as read_bones_model

BASE = {'M_Head', 'M_Body', 'M_EYE', 'M_transB_eyeshadow', 'M_MouthBag', 'M_Teeth', 'M_Tongue', 'M_Head_Caruncle', 'M_transB_eyelash', 'M_LowHead', 'M_LowEyeSh'}
FULL = {'M_transB_eyesha': 'M_transB_eyeshadow', 'M_transB_eyelas': 'M_transB_eyelash'}
MARK = 'source_2k19.json'


def is_2k19_folder(folder):
    return os.path.isfile(os.path.join(folder, MARK))


def join_split_zip(path):
    """name.zip + name.z01 .. name.zNN (a split archive) -> one ordinary zip next to a temp folder; None when `path` is not split"""
    base = path[:-4]
    parts = []
    k = 1
    while os.path.isfile('%s.z%02d' % (base, k)): parts.append('%s.z%02d' % (base, k)); k += 1
    if not parts: return None
    d = open(path, 'rb').read(); size = os.path.getsize(parts[0]); cat = b''.join(open(p, 'rb').read() for p in parts) + d
    i = cat.rfind(b'PK\x05\x06'); nd, cdd, nh, nt, cds, cdo, cl = struct.unpack_from('<HHHHIIH', cat, i + 4)
    b = bytearray(cat); cd0 = i - cds
    struct.pack_into('<HHHHII', b, i + 4, 0, 0, nt, nt, cds, cd0)
    p = cd0
    for _ in range(nt):
        dn = struct.unpack_from('<H', b, p + 34)[0]; lo = struct.unpack_from('<I', b, p + 42)[0]; fl, el, cm = struct.unpack_from('<HHH', b, p + 28)
        struct.pack_into('<H', b, p + 34, 0); struct.pack_into('<I', b, p + 42, lo + dn * size); p += 46 + fl + el + cm
    out = os.path.join(tempfile.mkdtemp(prefix='k19join_'), os.path.basename(path)); open(out, 'wb').write(b); return out


def _kind(path):
    """'pac' / 'zip' / None by file content, so an upload whose name lost its extension (an Android file picker names it 226810) still works"""
    try:
        with open(path, 'rb') as f: h = f.read(4)
    except OSError: return None
    if h in (b'EPK8', b'PACH', b'SHDC'): return 'pac'
    if h[:2] == b'PK': return 'zip'
    return None


def find_pacs(path):
    """a .pac, a folder holding .pac files, or a .zip (also split) holding them -> [pac paths]; None when it is not a 2K19 source"""
    if os.path.isfile(path) and (path.lower().endswith('.pac') or _kind(path) == 'pac'): return [path]
    if os.path.isdir(path):
        if is_2k19_folder(path): return None
        pacs = [os.path.join(r, f) for r, _, fs in os.walk(path) for f in sorted(fs) if f.lower().endswith('.pac')]
        has_mcd = any(f.lower().endswith('.mcd') for _, _, fs in os.walk(path) for f in fs)
        return pacs if pacs and not has_mcd else None
    if os.path.isfile(path) and (path.lower().endswith('.zip') or _kind(path) == 'zip'):
        try:
            z = path if not (path.lower().endswith('.zip') and os.path.isfile(path[:-4] + '.z01')) else join_split_zip(path)
            zf = zipfile.ZipFile(z); names = zf.namelist()
        except Exception: return None
        if any(n.lower().endswith('.mcd') for n in names) or not any(n.lower().endswith('.pac') for n in names): return None
        d = tempfile.mkdtemp(prefix='mod2k19_'); zf.extractall(d); return find_pacs(d)
    return None


def _title(stem):
    return 'M_' + '_'.join(p[:1].upper() + p[1:] for p in stem.split('_') if p)


def material_of(group, textures, kind):
    group = FULL.get(group, group)
    d = (textures or {}).get('g_mDiffusePrm')
    if d and d.lower().startswith('combin'): return 'M_Combinations'                                    # the beard / eyebrow layer: a second 'M_Head' that has its own strand texture
    if kind == 'base' or group.startswith('S_') or group in BASE: return group
    if group == 'M_Hair' or not d: return group
    return _title(d.lower())


def _tex_slots(textures):
    return {'color': textures.get('g_mDiffusePrm'), 'nrm': textures.get('g_mTNmlMapPrm') or textures.get('g_mNormalFxPrm')}


def _embedded(raw):
    """JBOY models stored inside another member (or at an offset): [bytes]"""
    out = []
    for m in re.finditer(b'JBOY', raw):
        o = m.start()
        if o + 12 > len(raw): continue
        L = struct.unpack_from('>I', raw, o + 4)[0]
        if struct.unpack_from('>I', raw, o + 8)[0] == 0x10 and 0 < L and o + 8 + L <= len(raw): out.append(raw[o:o + 8 + L])
    return out


def all_models(pac_path, pk, log=print):
    """EVERY JBOY model of the pack -> ({id: bytes}, {texture name: dds}).  Takes the PACH members, models hidden inside other members,
    models stored loose in the file, and the textures of the companion txNNNN.pac."""
    models, tex, seen = {}, {}, set()
    def add(i, raw, why):
        k = hashlib.md5(raw).digest()
        if k in seen: return
        seen.add(k)
        while i in models: i += 0x10000
        models[i] = raw
    for m in pk['members']:
        r = m.raw
        if r[:4] == b'JBOY': add(m.id, r, 'member')
        elif r[:4] == b'YOBJ': log('  member %04X is a little-endian YOBJ model: not supported yet, skipped' % m.id)
        elif len(r) > 48:
            t = jboy2k.textures_of(r)
            if t: tex.update(t)
            elif b'JBOY' in r:
                for n, e in enumerate(_embedded(r)): add(0x20000 + m.id * 16 + n, e, 'embedded')
    try:                                                                                          # loose / stored models and tables outside the PACH index
        for b in jboy2k.members(pac_path):
            if b[:4] == b'JBOY': add(0x30000 + len(models), b, 'loose')
            else:
                t = jboy2k.textures_of(b)
                if t:
                    for k, v in t.items(): tex.setdefault(k, v)
    except Exception as ex: log('  extra scan skipped (%s)' % ex)
    try:
        for tp in jboy2k.texture_packs(pac_path):
            log('  + textures from %s' % os.path.basename(tp))
            for b in jboy2k.members(tp):
                t = jboy2k.textures_of(b)
                if t:
                    for k, v in t.items(): tex.setdefault(k, v)
    except Exception as ex: log('  companion textures skipped (%s)' % ex)
    good, sigs = {}, set()
    for i, r in sorted(models.items()):
        try:
            j = jboy2k.read_jboy(r)
            sig = (len(j['bones']), tuple((m['group'], len(m['pos'])) for m in j['meshes']))
            if sig in sigs: continue                                                              # the same model found twice (PACH member + loose copy)
            sigs.add(sig); good[i] = r
            log('  model %05X: %d bones, %s' % (i, len(j['bones']), ', '.join('%s(%d)' % (m['group'], len(m['pos'])) for m in j['meshes']) or 'no meshes'))
        except Exception as ex: log('  model %05X could not be read (%s), skipped' % (i, ex))
    return good, tex


def extract(pac_path, out_dir, log=print):
    """2K19 pack -> out_dir (a 2K26-mod-like folder).  Returns the list of attire folder names"""
    pk = k19pac.read_pac(open(pac_path, 'rb').read()); k19pac.require_models(pk)
    models, tex = all_models(pac_path, pk, log)
    if 0 not in models: raise ValueError('this 2K19 pack has no body model (member 0000)')
    gear_ids = sorted(i for i in models if 0x5600 <= i < 0x5700)
    bmodel = jboy2k.read_jboy(models[0])
    base_groups = [m['group'] for m in bmodel['meshes']]
    own_gear = [g for g in base_groups if g not in BASE]
    folders = {'BaseModel': [(0, 'base', models[0])]}
    for i in models:
        if i == 0 or i in gear_ids: continue
        r = jboy2k.read_jboy(models[i]); gs = {FULL.get(m['group'], m['group']) for m in r['meshes']}
        if gs and gs <= BASE: folders['BaseModel'].append((i, 'all', models[i]))
    attires = []
    hair_models = [i for i in models if i != 0 and i not in gear_ids and ('BaseModel' not in folders or all(i != q[0] for q in folders['BaseModel']))]
    if gear_ids:
        for i in gear_ids: folders['attire_%04X' % i] = [(i, 'all', models[i])]; attires.append('attire_%04X' % i)
    elif own_gear:
        folders['attire_default'] = [(0, 'gear', models[0])]; attires.append('attire_default')
    else:
        folders['attire_default'] = []; attires.append('attire_default')
    hairy = [i for i in hair_models if {m['group'] for m in jboy2k.read_jboy(models[i])['meshes']} <= {'M_Hair', 'S_Hair'}]
    if len(hairy) > 1:                                                                                  # several hair styles in one pack (hair, hair2, ...): they are alternatives, take the first
        log('  %d hair models (%s): using %05X, the others are alternative styles' % (len(hairy), ', '.join('%05X' % i for i in hairy), hairy[0]))
        hair_models = [i for i in hair_models if i not in hairy[1:]]
    for a in attires:
        folders[a] += [(i, 'all', models[i]) for i in hair_models]
    for fol, lst in folders.items():
        d = os.path.join(out_dir, fol); os.makedirs(os.path.join(d, 'Textures'), exist_ok=True)
        for mid, tag, raw in lst:
            open(os.path.join(d, 'model_%04X.%s.jboy' % (mid, tag)), 'wb').write(raw)
            for me in jboy2k.read_jboy(raw)['meshes'] if False else Mcd19(os.path.join(d, 'model_%04X.%s.jboy' % (mid, tag))).meshes:
                mat = me['material']; stem = mat.lower(); stem = stem[2:] if stem.startswith('m_') else stem
                sl = _tex_slots(me['textures'])
                if any(t in stem for t in ('hair', 'combin', 'beard', 'stache', 'goatee', 'facial')):         # hair cards: the strand cut-out is the ALPHA of the normal map; the colour map holds the dye colour (often just black)
                    nt = (sl['nrm'] or '').lower(); ct = (sl['color'] or '').lower()
                    try:
                        import textures as TX
                        from PIL import Image
                        if nt in tex:
                            a = np.asarray(TX.decode(tex[nt]).convert('RGBA'))[:, :, 3]
                            if a.min() < 40 and 0.02 < (a > 128).mean() < 0.8:
                                f = os.path.join(d, 'Textures', stem + '_rai.png')
                                if not os.path.isfile(f): Image.fromarray(np.dstack([a, a, np.zeros_like(a), np.full_like(a, 255)])).save(f)
                        if ct in tex:
                            c = np.asarray(TX.decode(tex[ct]).convert('RGB')).reshape(-1, 3).astype(float).mean(0)
                            open(os.path.join(d, 'Textures', stem + '_rgb.txt'), 'w').write('%d %d %d' % tuple(int(max(v, 20)) for v in c))
                    except Exception as ex: log('  hair map of %s skipped (%s)' % (stem, ex))
                for kind, suf in (('color', '_color'), ('nrm', '_nrm')):
                    t = sl[kind]
                    if t and t.lower() in tex:
                        f = os.path.join(d, 'Textures', stem + suf + '.dds')
                        if not os.path.isfile(f): open(f, 'wb').write(tex[t.lower()])
    json.dump(dict(pac=os.path.abspath(pac_path), attires=attires, gear_models=[hex(i) for i in gear_ids]), open(os.path.join(out_dir, MARK), 'w'))
    log('2K19 pack %s: %d attire(s) %s, %d textures' % (os.path.basename(pac_path), len(attires), attires, len(tex)))
    return attires


def prepare(path, log=print):
    """-> folder path ready for engine.ModSource, or None when `path` is not a 2K19 source"""
    pacs = find_pacs(path)
    if not pacs: return None
    key = hashlib.md5(('v4|' + '|'.join(pacs) + str(os.path.getmtime(pacs[0]))).encode()).hexdigest()[:10]
    d = os.path.join(tempfile.gettempdir(), 'empirek14_2k19_%s' % key)
    if not is_2k19_folder(d):
        os.makedirs(d, exist_ok=True)
        if len(pacs) > 1: log('  several .pac files found: using %s' % os.path.basename(pacs[0]))
        extract(pacs[0], d, log)
    return d


def _adopt_orphans(bones):
    """2K19 muscle / helper bones (m012_0102 ...) have no parent: the porter would drag their vertices to the pelvis. Each one is hung on the nearest J_ joint, keeping its world matrix"""
    from jboy19 import world_mats
    from scipy.spatial.transform import Rotation as Rot
    W = world_mats(bones); J = [i for i, b in enumerate(bones) if b['name'].startswith('J_') and b['parent'] >= 0 and not b['name'].split('_')[1].startswith(('Tongue', 'Eye', 'Jaw'))]
    if not J: return
    Pj = np.array([W[i][3, :3] for i in J]); n = 0
    for i, b in enumerate(bones):
        if b['parent'] >= 0 or b['name'] in ('vector', 'J_Hips'): continue
        p = J[int(np.argmin(np.linalg.norm(Pj - W[i][3, :3], axis=1)))]
        M = W[i] @ np.linalg.inv(W[p])
        b['parent'] = p; b['T'] = [float(v) for v in M[3, :3]]
        b['E'] = [float(-v) for v in Rot.from_matrix(M[:3, :3]).as_euler('XYZ')]; n += 1


def _unwrap_uv(uv):
    """some 2K19 packs store a piece's UVs one or two whole tiles away (v in -2 .. -1): bring a piece that fits in one tile back into 0 .. 1"""
    uv = np.array(uv, dtype=np.float64)
    if not len(uv): return uv
    for a in (0, 1):
        lo, hi = float(uv[:, a].min()), float(uv[:, a].max())
        if (lo < -0.01 or hi > 1.01) and hi - lo <= 1.05: uv[:, a] -= np.floor(lo + 1e-3)
    return uv


class Mcd19:
    """mcd26.Mcd look-alike for one JBOY model of a 2K19 pack (file name model_XXXX.<base|gear|all>.jboy)"""

    def __init__(s, path):
        s.path = path; tag = path.rsplit('.', 2)[-2] if path.count('.') >= 2 else 'all'
        raw = open(path, 'rb').read(); b = read_bones_model(raw); s.bones = [dict(name=x['name'], parent=x['parent'], T=list(x['T']), E=list(x['E'])) for x in b['bones']]
        _adopt_orphans(s.bones)
        r = jboy2k.read_jboy(raw); kind = 'base' if tag == 'base' else 'attire'
        s.meshes, s.lods, s.objects, s.version = [], [[]], [], 0x2019
        for me in r['meshes']:
            g = FULL.get(me['group'], me['group'])
            comb = material_of(g, me['textures'], 'attire') == 'M_Combinations'
            if tag == 'base' and (g not in BASE or comb): continue
            if tag == 'gear' and g in BASE and not comb: continue
            if me['n'] == 0 or len(me['tris']) == 0 or g.lower().startswith('ar_'): continue                  # (ar_ground12 and the like are helper dummies)
            k = len(s.meshes); mat = material_of(g, me['textures'], kind)
            s.meshes.append(dict(material=mat, n=me['n'], sb=me['bone'].astype(np.int64), sw=me['weight'].astype(float), textures=me['textures'], inf=me['bone'].shape[1],
                                 pos=me['pos'].astype(np.float64), nrm=me['nrm'].astype(np.float64), uv=_unwrap_uv(me['uv'])))
            s.lods[0].append(dict(mesh=k, tri=me['tris'][:, [1, 0, 2]].astype(np.int64), subs=[]))

    def stream(s, k, sem):
        m = s.meshes[k]
        return {'POSITION': m['pos'], 'NORMAL': m['nrm'], 'TEXCOORD': m['uv']}.get(sem)

    def obj_of(s, k, lod=0): return ''
