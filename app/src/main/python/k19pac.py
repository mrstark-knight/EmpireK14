"""WWE 2K19 character pack (chNNNNN.pac).

Containers (what is read; written back the way it was found):
  EPK8 wrapper  header 0x800 (u32 @4 = 12 + 16 * entries, u32 @8 = body size) | index @0x800: "EMD " u16 count*4 + flags, entries {name[8], u32 sector,
                u32 size/0x100} | body @0x4000 (+ sector * 0x800): the real container, 0x800-aligned | 0x800 zero trailer
  PACH          "PACH" u32 count u32 0 | count x {u32 id, u32 offset, u32 size} | members.  Offsets are measured from the end of the table (8 + 12 * count)
                - or from PACH + 0x80 in packs with few members: the data start is found by checking which candidate puts a member header on every member
  SHDC          count @0x38, table @ u32(0x1c): count x {u32 id, u32 offset, u32 size, u32 extra}, offsets from the start of the container
  A PACH / SHDC file without the EPK8 wrapper is read and written without it.
Members:  "ZLIB" u32 4656 u32 packed u32 unpacked | zlib stream
          "OODL" (Kraken) / "NONE" / "RAW " : 24 byte header, u32 raw size @16, u32 packed size @20 | stream.  Kraken needs the game's oo2core DLL
          (core/oodle.py finds it); a pack whose Kraken members cannot be read is still read - those members are kept byte for byte.
          anything else: stored raw.
Members that were read from OODL / NONE / RAW chunks are written back as ZLIB.
"""
import struct
import zlib

import oodle19 as OO

PACH_DATA = 0x80
CODECS = (b'ZLIB', b'OODL', b'NONE', b'RAW ')
OODLE_HELP = ('this pack has members compressed with Oodle (Kraken). Copy oo2core_6_win64.dll from your WWE 2K19 game folder next to EmpireK19 '
              '(or set the environment variable EMPIREK19_OODLE to its path) and try again')


class Member:
    def __init__(self, mid, raw, slot=0, comp=True, problem='', chunk=None):
        self.id, self.raw, self.slot, self.comp = mid, raw, slot, comp      # comp: stored as a ZLIB member (False = stored raw); slot: minimum slot size (zero slack)
        self.problem = problem        # not empty: the member could not be opened - `chunk` (its original bytes) is written back untouched
        self.chunk = chunk


NeedsOodle = OO.NeedsOodle


def _u32(d, o):
    return struct.unpack_from('<I', d, o)[0]


def _locate(data):
    """-> dict(kind, base, wrap, entries[(id, absolute offset, size, extra)], dstart, zconst)"""
    wrap = data[:4] == b'EPK8'
    if wrap:
        assert struct.unpack_from('<H', data, 0x804)[0] // 4 == 1, 'expected one EPK8 entry'
        base = 0x4000 + _u32(data, 0x814) * 0x800
    else:
        base = 0
    magic = bytes(data[base:base + 4])
    if magic == b'PACH':
        n = _u32(data, base + 4)
        assert 0 < n < 4096, 'the PACH block claims an impossible member count'
        tab = [struct.unpack_from('<3I', data, base + 8 + 12 * k) for k in range(n)]
        need = 8 + 12 * n
        cands = [need, PACH_DATA] + [c for c in (0x100, 0x200, 0x400, 0x800, 0x1000) if c != PACH_DATA]
        cands += [need + (-need) % a for a in (0x10, 0x20, 0x40, 0x80, 0x100, 0x800)]
        found = None
        for dstart in cands:
            if dstart < need:
                continue
            good = sum(bytes(data[base + dstart + off:base + dstart + off + 4]) in CODECS for _i, off, _s in tab)
            if good >= max(1, len(tab) // 2) and bytes(data[base + dstart + tab[0][1]:base + dstart + tab[0][1] + 4]) in CODECS:
                found = dstart
                break
        if found is None:
            found = need                             # the layout the game's own packs use: data right after the table; members without a codec header are raw
        zc = 4656
        for _i, off, _s in tab:
            fo = base + found + off
            if bytes(data[fo:fo + 4]) == b'ZLIB':
                zc = _u32(data, fo + 4)
                break
        ents = [(mid, base + found + off, size, 0) for mid, off, size in tab]
        return dict(kind='PACH', base=base, wrap=wrap, entries=ents, dstart=found, zconst=zc)
    if magic == b'SHDC':
        n = _u32(data, base + 0x38)
        assert 0 < n < 4096, 'the SHDC block claims an impossible entry count'
        table = base + _u32(data, base + 0x1C)
        ents = []
        for k in range(n):
            mid, off, size, extra = struct.unpack_from('<4I', data, table + 16 * k)
            assert base + off + size <= len(data), f'entry {mid:04X} runs past the end of the file'
            ents.append((mid, base + off, size, extra))
        return dict(kind='SHDC', base=base, wrap=wrap, entries=ents, dstart=0, zconst=4656, table=table)
    raise AssertionError(f'unknown pack layout (container starts with {magic!r}; expected PACH or SHDC)')


def _layout(data):
    """(pach offset, member count, [(id, off, size)], data start inside the PACH blob, ZLIB constant) - kept for older callers; PACH only"""
    L = _locate(data)
    assert L['kind'] == 'PACH', 'not a PACH pack'
    origin = L['base'] + L['dstart']
    return L['base'], len(L['entries']), [(i, o - origin, s) for i, o, s, _x in L['entries']], L['dstart'], L['zconst']


def _unpack_member(chunk):
    """chunk bytes -> (raw bytes, was compressed). Raises NeedsOodle when a Kraken stream needs the DLL"""
    tag = bytes(chunk[:4])
    if tag == b'ZLIB':
        packed, usize = _u32(chunk, 8), _u32(chunk, 12)
        raw = zlib.decompress(bytes(chunk[16:16 + packed]))
        assert len(raw) == usize
        return raw, True
    if tag in (b'OODL', b'NONE', b'RAW '):
        return OO.unwrap(chunk), True
    return bytes(chunk), False


def read_pac(data):
    L = _locate(data)
    members = []
    for mid, fo, size, extra in L['entries']:
        chunk = bytes(data[fo:fo + size])
        try:
            raw, comp = _unpack_member(chunk)
            members.append(Member(mid, raw, size, comp))
        except OO.NeedsOodle as e:
            members.append(Member(mid, b'', size, True, problem=str(e), chunk=chunk))
    out = dict(kind=L['kind'], wrap=L['wrap'], header=bytes(data[:0x800]) if L['wrap'] else b'',
               name=bytes(data[0x80C:0x814]) if L['wrap'] else b'', flags=bytes(data[0x806:0x80C]) if L['wrap'] else b'',
               pach_data=L['dstart'], zconst=L['zconst'], members=members)
    return out


def unreadable(pac):
    return [m for m in pac['members'] if m.problem]


def require_models(pac):
    """a pack whose model members could not be opened is useless to the porter: say why (usually: Oodle DLL missing)"""
    bad = unreadable(pac)
    if bad and not any(m.raw[:4] == b'JBOY' for m in pac['members']):
        raise NeedsOodle(bad[0].problem)


def write_pac(template, members, level=9):
    """template: the original pack bytes (its wrapper header, entry name, flags and container kind are kept); members: [Member]"""
    L = _locate(template)
    if L['kind'] == 'SHDC':
        return _write_shdc(template, L, members, level)
    zc = L['zconst']
    dstart = L['dstart']
    if dstart == 8 + 12 * len(L['entries']):      # the template packs its data right after the table: so does the result, whatever the member count
        dstart = 8 + 12 * len(members)
    blobs = []
    for m in members:
        if m.problem:
            blobs.append(m.chunk)                  # not opened = not touched
        elif m.comp:
            z = zlib.compress(m.raw, level)
            blobs.append(b'ZLIB' + struct.pack('<III', zc, len(z), len(m.raw)) + z)
        else:
            blobs.append(bytes(m.raw))
    table = bytearray()
    body = bytearray()
    for m, b in zip(members, blobs):
        size = max(len(b), m.slot) if m.slot else len(b)
        table += struct.pack('<III', m.id, len(body), size)
        body += b + b'\0' * (size - len(b))
        body += b'\0' * ((-len(body)) % 4)
    if 8 + 12 * len(members) > dstart:
        # more members than the table had room for: the data starts right after the (now longer) table - exactly 8 + 12 * count, the
        # way the game's own packs with big tables are laid out (rounding it up to 0x80 shifted every member by the difference)
        dstart = 8 + 12 * len(members)
    pach = bytearray(dstart)
    pach[0:4] = b'PACH'
    struct.pack_into('<II', pach, 4, len(members), 0)
    assert 8 + 12 * len(members) <= dstart, 'member table does not fit before the data start'
    pach[8:8 + len(table)] = table
    pach += body
    if not L['wrap']:
        return bytes(pach)
    pach += b'\0' * ((-len(pach)) % 0x800)
    return _wrap(template, pach)


def _wrap(template, container):
    hdr = bytearray(template[:0x800])
    index = bytearray(0x3800)
    index[0:4] = b'EMD '
    struct.pack_into('<H', index, 4, 4)
    index[6:12] = template[0x806:0x80C]
    index[12:20] = template[0x80C:0x814]
    struct.pack_into('<II', index, 20, 0, len(container) // 0x100)
    struct.pack_into('<I', hdr, 4, 12 + 16)
    struct.pack_into('<I', hdr, 8, len(container))
    return bytes(hdr) + bytes(index) + bytes(container) + b'\0' * 0x800


def _write_shdc(template, L, members, level):
    """SHDC: the container header and table position are kept as found; only the table rows (offset / size) and the data are rewritten.
    Header words that held the old container length are updated. Checked by reading the result back; not verified in the game."""
    base, table = L['base'], L['table']
    old_end = max(o + s for _i, o, s, _x in L['entries'])
    extra = {i: x for i, _o, _s, x in L['entries']}
    zc = L['zconst']
    blobs = []
    for m in members:
        if m.problem:
            blobs.append(m.chunk)
        elif m.comp:
            z = zlib.compress(m.raw, level)
            blobs.append(b'ZLIB' + struct.pack('<III', zc, len(z), len(m.raw)) + z)
        else:
            blobs.append(bytes(m.raw))
    head = bytearray(template[base:table])
    first = min(o for _i, o, _s, _x in L['entries']) - base
    pos = table - base + 16 * len(members)
    pos += (-pos) % 16
    data_start = max(pos, first if first >= pos else pos)
    rows, body = [], bytearray()
    for m, b in zip(members, blobs):
        size = max(len(b), m.slot) if m.slot else len(b)
        rows.append(struct.pack('<4I', m.id, data_start + len(body), size, extra.get(m.id, 0)))
        body += b + b'\0' * (size - len(b))
        body += b'\0' * ((-len(body)) % 4)
    old_len = old_end - base
    new_len = data_start + len(body)
    struct.pack_into('<I', head, 0x38, len(members))
    for o in range(4, min(len(head), 0x38) - 3, 4):          # words that were the container length
        if struct.unpack_from('<I', head, o)[0] in (old_len, old_len + (-old_len) % 0x10, old_len + (-old_len) % 0x800):
            struct.pack_into('<I', head, o, new_len)
    cont = bytearray(head) + b''.join(rows)
    cont += b'\0' * (data_start - len(cont))
    cont += body
    if not L['wrap']:
        return bytes(cont)
    cont += b'\0' * ((-len(cont)) % 0x800)
    out = _wrap(template, cont)
    back = read_pac(out)                                      # self check: what was written reads back the same
    assert [(m.id, m.raw if not m.problem else m.chunk) for m in back['members']] == [(m.id, m.raw if not m.problem else m.chunk) for m in members], 'SHDC write check failed'
    return out
