import struct
def bpe_block(d,p):
    left=list(range(256)); right=[0]*256; c=0
    while True:
        count=d[p]; p+=1
        if count>127: c+=count-127; count=0
        if c==256: break
        for i in range(count+1):
            left[c]=d[p]; p+=1
            if c!=left[c]: right[c]=d[p]; p+=1
            c+=1
        if c>=256: break
    size=d[p]|(d[p+1]<<8); p+=2
    end=p+size; exp=[bytes((i,)) for i in range(256)]; done=[l == i for i, l in enumerate(left)]
    def ex(c):                                   # expansion of a code, memoised (bytes join runs in C - several times faster than a per-byte stack)
        if done[c]: return exp[c]
        done[c] = True; exp[c] = ex(left[c]) + ex(right[c]); return exp[c]
    for c in range(256):
        if not done[c]: ex(c)
    out = b''.join(map(exp.__getitem__, d[p:end])); p = end
    return bytes(out),p
def bpe_decode(d,pos):
    assert d[pos:pos+4]==b'BPE '
    blk,csz,dsz=struct.unpack_from('<III',d,pos+4)
    p=pos+16; out=bytearray(); n=0
    while len(out)<dsz and p<pos+16+csz+16:
        o,p=bpe_block(d,p); out+=o; n+=1
    return bytes(out),p,n,(blk,csz,dsz)

def bpe_store(data, blk=4000):
    """'compress' without compressing: every block uses the empty pair table (ff 80 fe) so bytes pass through unchanged.
    Valid BPE stream the game's decoder accepts (same table the original encoder emits for incompressible blocks)."""
    out=bytearray()
    for i in range(0,len(data),blk):
        c=data[i:i+blk]; out+=b'\xff\x80\xfe'+struct.pack('<H',len(c))+c
    return b'BPE '+struct.pack('<III',0x100,len(out),len(data))+bytes(out)

def _enc_table(left,right):
    o=bytearray(); c=0
    while c<256:
        n=c
        while n<256 and left[n]==n: n+=1
        gap=n-c
        if gap>0:
            if n==256 and gap<=128:
                o.append(127+gap); return bytes(o)
            if gap>128:
                o.append(127+128); c+=128          # skip 128, then one identity entry
                o.append(c); c+=1
                continue
            o.append(127+gap); c+=gap               # skip, then first literal entry follows implicitly
            o.append(left[c]); o.append(right[c]); c+=1
            continue
        r=c
        while r<256 and r-c<128 and left[r]!=r: r+=1
        o.append(r-c-1)
        for k in range(c,r): o.append(left[k]); o.append(right[k])
        c=r
    return bytes(o)

def bpe_block_encode(chunk, maxpass=40, minfreq=4):
    from collections import Counter
    buf=list(chunk); left=list(range(256)); right=[0]*256
    free=[b for b in range(256) if b not in set(buf)]
    k=0
    while free and k<maxpass:
        cnt=Counter(zip(buf,buf[1:]))
        if not cnt: break
        pr,n=cnt.most_common(1)[0]
        if n<minfreq: break
        code=free.pop(0); left[code]=pr[0]; right[code]=pr[1]
        nb=[]; i=0; L=len(buf)
        while i<L:
            if i+1<L and buf[i]==pr[0] and buf[i+1]==pr[1]: nb.append(code); i+=2
            else: nb.append(buf[i]); i+=1
        buf=nb; k+=1
    return _enc_table(left,right)+struct.pack('<H',len(buf))+bytes(buf)

def bpe_encode(data, blk=4000, **kw):
    out=bytearray()
    for i in range(0,len(data),blk): out+=bpe_block_encode(data[i:i+blk],**kw)
    return b'BPE '+struct.pack('<III',0x100,len(out),len(data))+bytes(out)
