"""WWE 2K19 character pack (EPK8) reader/writer.
0x0000 EPK8 header (0x20) | 0x0800 EMD block | PACH table (normally at 0x4000): 'PACH', count, then (id, offset, size) x count |
members start at 'base' = end of the table (offsets are relative to it; with 10 members that is 0x4080).
A member is either 'ZLIB',0x1230,comp,decomp + zlib stream (size = comp + 16) or stored raw (e.g. after editing with other tools). 4-byte aligned |
zero pad to 0x800 | trailer ('EOP5...')."""
import struct, zlib


def _layout(d):
    """-> (pach position, member data base) found from the pack itself (the data start depends on the number of members)"""
    pach = d.find(b'PACH', 0, 0x20000)
    if pach < 0: raise ValueError('no PACH table found')
    n = struct.unpack_from('<I', d, pach + 4)[0]
    if not 0 < n < 4096: raise ValueError('implausible member count %d' % n)
    table_end = pach + 8 + 12 * n
    z = d.find(b'ZLIB', table_end, table_end + 0x400)
    return pach, (z if z >= 0 else (table_end + 0x7f) & ~0x7f)


def read_pac(path):
    d = open(path, 'rb').read(); pach, base = _layout(d)
    n = struct.unpack_from('<I', d, pach + 4)[0]; mem = []
    for k in range(n):
        i, off, size = struct.unpack_from('<III', d, pach + 8 + 12 * k)
        o = base + off
        if o + size > len(d) or o < 0: raise ValueError('member %d lies outside the file (offset 0x%x, size %d)' % (k, o, size))
        if d[o:o + 4] == b'ZLIB':
            _, c, us = struct.unpack_from('<III', d, o + 4)
            mem.append(dict(id=i, comp=d[o:o + 16 + c], data=None, size=us))
        else:                                                  # stored without compression
            blob = d[o:o + size]; mem.append(dict(id=i, comp=blob, data=blob, size=len(blob), raw=True))
    return d, mem


def inflate(m):
    if m['data'] is None: m['data'] = zlib.decompress(m['comp'][16:])
    return m['data']


def pack_member(data, level=9):
    c = zlib.compress(data, level)
    return b'ZLIB' + struct.pack('<III', 0x1230, len(c), len(data)) + c


def write_pac(orig, mem):
    """mem: list of dict(id, comp=bytes|None, data=bytes|None, raw=bool). Members with comp None are compressed from data,
    unless raw is set (the original member was stored uncompressed, so it stays that way)."""
    pach, base = _layout(orig)
    body = bytearray(); ents = []
    for m in mem:
        if m.get('comp'): blob = m['comp']
        elif m.get('raw'): blob = m['data']
        else: blob = pack_member(m['data'])
        while len(body) % 4: body.append(0)
        ents.append((m['id'], len(body), len(blob))); body += blob
    end = base + len(body); aligned = (end + 0x7ff) & ~0x7ff
    out = bytearray(orig[:base])
    out[pach:pach + 4] = b'PACH'; struct.pack_into('<I', out, pach + 4, len(mem))
    t = bytearray()
    for e in ents: t += struct.pack('<III', *e)
    out[pach + 8:pach + 8 + len(t)] = t
    struct.pack_into('<I', out, 8, aligned - pach); struct.pack_into('<I', out, 0x800 + 24, (aligned - pach) // 256)
    out += body
    out += b'\0' * (aligned - len(out))
    tail = orig.rfind(b'EOP5'); out += orig[tail:] if tail > base else orig[-0x800:]
    return bytes(out)
