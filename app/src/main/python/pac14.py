"""WWE 2K14 (Xbox 360) character .pac reader/writer  [EPK8 container]
  0x0000  'EPK8' (LE): u32 n, u32 payload size (PACH start .. EOP5 start), u32 7 ...
  0x0800  'EMD ' table (8-char ids + sizes; left untouched)
  0x4000  one or more PACH sections, each 0x800-aligned:
            'PACH', u32 count, 8 zero bytes, u32 first_off, then (id, off, size) x N, then member data.
            Offsets are relative to the first 'BPE ' (= end of the table); the first member is IMPLICIT
            (it is the 'BPE ' stream at offset 0, size = first listed offset).  Members are Yuke's BPE streams.
  end     'EOP5/plugin version 1.26' + build strings (kept verbatim)
Member ids seen:  implicit/0x2710/0x4e20/0x4e22/0x1c = JBOY models (big-endian)   0xa,0xc,0xd,0xe,0xf = texture containers (LE, standard DDS inside)
                  0x28/0x32/0x3c/0x3d/0x50 = text/param tables   0x64 = nested PACH   0x6e = YANM   0x9c40/0x9c4a = DUMY+POF0
"""
import struct
from bpe import bpe_decode, bpe_encode
U=lambda d,o:struct.unpack_from('<I',d,o)[0]

def find_sections(d):
    sec=[]; o=0x4000
    while o<len(d)-8:
        if d[o:o+4]==b'PACH' and 0<U(d,o+4)<64 and d.find(b'BPE ',o+0x14,o+0x400)>0: sec.append(o); 
        o+=0x800
    return sec

def read_section(d,P):
    base=d.find(b'BPE ',P+0x14,P+0x400)
    ents=[]; o=P+0x14
    while o+12<=base: ents.append((U(d,o),U(d,o+4),U(d,o+8))); o+=12
    first=U(d,P+0x10)
    mem=[]
    out,_,_,_=bpe_decode(d,base); mem.append(dict(id=None,data=out,orig=out,blob=d[base:base+first]))
    for (i,off,sz) in ents:
        a=base+off; o2,_,_,_=bpe_decode(d,a); mem.append(dict(id=i,data=o2,orig=o2,blob=d[a:a+sz]))
    return dict(P=P,base=base,hdr=bytes(d[P:base]),mem=mem)

def read_pac(d):
    assert d[:4]==b'EPK8'
    secs=[read_section(d,P) for P in find_sections(d)]
    return secs

DEFAULT_IDS = [b'00026102', b'00026104', b'00026106', b'00026108']       # EMD ids of attire 1, 2 ... (as in packs that carry a ring + an entrance attire)


def write_pac(orig, secs, ids=None):
    """secs: PACH sections to write (1 = single attire, 2 = ring attire + entrance attire in one .pac)"""
    n = len(secs); out = bytearray(orig[:0x4000]); emd = []
    old_n = max(1, struct.unpack_from('<H', orig, 0x804)[0] // 4)
    if ids is None:
        ids = [bytes(orig[0x80c + 0x10 * k:0x814 + 0x10 * k]) if k < old_n else DEFAULT_IDS[min(k, 3)] for k in range(n)]
    for s in secs:
        blobs = [(m['blob'] if m.get('blob') is not None and m['data'] == m.get('orig') else bpe_encode(m['data'])) for m in s['mem']]
        offs = []; off = 0
        for b in blobs:
            offs.append(off); off += len(b)
            while off % 4: off += 1
        hdr = bytearray(s['hdr'])
        struct.pack_into('<I', hdr, 0x10, len(blobs[0]))
        for k, m in enumerate(s['mem'][1:], 1):
            struct.pack_into('<III', hdr, 0x14 + 12 * (k - 1), m['id'], offs[k], len(blobs[k]))
        start = len(out); assert start % 0x800 == 0
        out += hdr
        body = bytearray()
        for k, b in enumerate(blobs):
            body += b'\0' * (offs[k] - len(body)); body += b
        out += body; emd.append((start, len(out))); out += b'\0' * ((-len(out)) % 0x800)
    # EPK8 header + EMD table: one record per section  (id8, start / 0x800 from the first PACH, used size / 256)
    struct.pack_into('<I', out, 4, 12 + 16 * n); struct.pack_into('<H', out, 0x804, 4 * n)
    out[0x80c:0x80c + 16 * n + 16] = b'\0' * (16 * n + 16)
    for i, (st, used) in enumerate(emd):
        b0 = 0x80c + 0x10 * i
        out[b0:b0 + 8] = ids[i]; struct.pack_into('<I', out, b0 + 8, (st - 0x4000) // 0x800); struct.pack_into('<I', out, b0 + 12, -(-(used - st) // 256))
    tail = orig.rfind(b'EOP5'); payload = len(out) - 0x4000
    out += orig[tail:]
    struct.pack_into('<I', out, 8, payload)
    return bytes(out)
