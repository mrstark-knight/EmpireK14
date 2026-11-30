"""WWE 2K19 JBOY writer (big-endian Yuke's YOBJ, 184-byte mesh records).
Layout (mirrors Zilla Fatu's own models): header 0x58 | mesh records | per mesh [vtx-block ptr list, vtx blocks (28 B), weights
(8 B x slots), uv (8 B), 12 B array (w29), strip headers (12 B), strip indices, param ptr list, params (24 B)] | bones | texture
names | groups | shape names | palette struct. Every pointer is an offset from byte 8 and is listed in the POF0 table."""
import struct, numpy as np
from jboy19 import U, F, nm, read_jboy

def pof_decode(b):
    offs=[];cur=0;i=0
    while i<len(b):
        t=b[i]>>6
        if t==0:break
        if t==1:v=b[i]&0x3f;i+=1
        elif t==2:v=((b[i]&0x3f)<<8)|b[i+1];i+=2
        else:v=((b[i]&0x3f)<<24)|(b[i+1]<<16)|(b[i+2]<<8)|b[i+3];i+=4
        cur+=v*4;offs.append(cur)
    return offs
def pof_encode(offs):
    o=bytearray();cur=0
    for off in sorted(offs):
        v=(off-cur)//4;cur=off
        if v<0x40:o.append(0x40|v)
        elif v<0x4000:o+=bytes([0x80|(v>>8),v&0xff])
        else:o+=bytes([0xc0|(v>>24),(v>>16)&255,(v>>8)&255,v&255])
    while len(o)%4:o.append(0)
    return bytes(o)

def name16(s): b=s.encode('latin1')[:15]; return b+b'\0'*(16-len(b))

def raw_mesh(x,m,i):
    """everything of mesh i needed to write it back byte-exact in meaning"""
    p=m['meshes'][i]; w=list(p['w']); n=w[0]; slots=w[23]
    vp=w[26]+8; nblk=p['blocks']
    blocks=[x[U(x,vp+4*k)+8:U(x,vp+4*k)+8+28*n] for k in range(nblk)]
    wb=x[w[27]+8:w[27]+8+8*n*slots]; ub=x[w[28]+8:w[28]+8+8*n]; tb=x[w[29]+8:w[29]+8+12*n]
    ip=w[39]+8; strips=[]
    for j in range(p['nstrips']):
        q=ip+12*j; prim=U(x,q); cnt=U(x,q+4); ptr=U(x,q+8)+8
        strips.append((prim,np.frombuffer(x,dtype='>u2',count=cnt,offset=ptr).astype('>u2').copy()))
    params=[]
    for k in range(w[37]):
        pp=U(x,w[38]+8+4*k)+8; typ,size=struct.unpack_from('>HH',x,pp+16)
        params.append((nm(x,pp),typ,x[pp+20:pp+size]))
    return dict(w=w,n=n,slots=slots,blocks=blocks,wb=wb,ub=ub,tb=tb,strips=strips,params=params)

def build(m, x, meshes):
    """m/x: parsed template model + its bytes (skeleton, textures, groups, shape names, palette are copied);
    meshes: list of mesh dicts as returned by raw_mesh (w = 46 descriptor words; pointers are rebuilt)."""
    o=bytearray(m['bas']); ptrs=[]; B=8
    def put32(at,v): struct.pack_into('>I',o,at,v&0xffffffff)
    def ptr(at,target): put32(at,target-B); ptrs.append(at-B)
    nm_=len(meshes); descAt=len(o); o+=b'\0'*(184*nm_)
    for i,me in enumerate(meshes):
        w=list(me['w']); n=me['n']; slots=me['slots']; nb=len(me['blocks'])
        vl=len(o); o+=b'\0'*(4*nb)
        vds=[]
        for blk in me['blocks']:
            vds.append(len(o)); o+=blk
        wd=len(o); o+=me['wb']; ud=len(o); o+=me['ub']; td=len(o); o+=me['tb']
        ih=len(o); o+=b'\0'*(12*len(me['strips'])); ids=[]
        for _,idx in me['strips']:
            ids.append(len(o)); o+=np.asarray(idx,dtype='>u2').tobytes()
        while len(o)%4:o.append(0)
        pl=len(o); o+=b'\0'*(4*len(me['params'])); pat=[]
        for name,typ,val in me['params']:
            pat.append(len(o)); o+=name16(name)+struct.pack('>HH',typ,20+len(val))+val
        for k,vd in enumerate(vds): ptr(vl+4*k,vd)
        for k,(prim,idx) in enumerate(me['strips']):
            put32(ih+12*k,prim if prim>255 else prim<<24); put32(ih+12*k+4,len(idx)); ptr(ih+12*k+8,ids[k])
        for k,a in enumerate(pat): ptr(pl+4*k,a)
        w[0]=n; w[1]=len(me['strips']); w[23]=slots; w[25]=nb; w[37]=len(me['params']); w[40]=n
        d=descAt+184*i
        for k in range(46): put32(d+4*k,w[k])
        ptr(d+4*26,vl); ptr(d+4*27,wd); ptr(d+4*28,ud); ptr(d+4*29,td); ptr(d+4*38,pl); ptr(d+4*39,ih)
    while (len(o)-B)%16: o.append(0)
    # skeleton / textures / groups / shape names / palette: copied from the template
    nb_=m['nbones']; boneAt=len(o)
    bp=U(x,40)+8; o+=x[bp:bp+80*nb_]
    texAt=len(o); names=me_tex=m['tex_out'] if 'tex_out' in m else m['tex']
    for t in names: o+=name16(t)
    ntex=len(names)
    grpAt=len(o); gp=U(x,48)+8; ng=U(x,52); o+=x[gp:gp+32*ng]
    shAt=len(o); ns=U(x,72); sp=U(x,76)+8; o+=x[sp:sp+16*ns]
    palAt=len(o); ps=U(x,84)+8; pn=U(x,ps); po=U(x,ps+4)+8
    o+=struct.pack('>II',pn,0)+x[po:po+4*pn]; ptr(palAt+4,palAt+8)
    # header
    hdr=bytearray(x[:m['bas']]); o[:m['bas']]=hdr
    put32(24,nm_); ptr(28,descAt); put32(32,nb_); put32(36,ntex)
    ptr(40,boneAt); ptr(44,texAt); ptr(48,grpAt); put32(52,ng); put32(72,ns); ptr(76,shAt); ptr(84,palAt)
    ln=len(o)-8; o[0:4]=b'JBOY'; put32(4,ln); put32(12,ln)
    pof=pof_encode(ptrs)
    return bytes(o)+b'POF0'+struct.pack('>I',len(pof))+pof

