"""WWE 2K19 JBOY (Yuke's, big-endian) reader - python port of PortIT YukesPack.ReadJboy, with raw offsets kept for writing."""
import struct, zlib, re

def U(x,o): return struct.unpack_from('>I',x,o)[0]
def F(x,o): return struct.unpack_from('>f',x,o)[0]
def nm(x,o):
    b=x[o:o+16]; z=b.find(b'\0'); b=b if z<0 else b[:z]
    return b.decode('latin1')

def pac_members(path):
    b=open(path,'rb').read(); out=[]
    for m in re.finditer(b'ZLIB',b):
        o=m.start()
        mark,c,u=struct.unpack_from('<III',b,o+4)
        if mark!=4656: continue
        try: out.append((o,zlib.decompress(b[o+16:o+16+c])))
        except Exception: pass
    return out

def read_jboy(x):
    count=U(x,24); bas=U(x,28)+8; nb=U(x,32); nt=U(x,36)
    older=bas<88
    m=dict(count=count,bas=bas,nbones=nb,ntex=nt,older=older,bones=[],meshes=[],groups=[],hdr=x[:bas])
    bp=U(x,40)+8
    for i in range(nb):
        o=bp+80*i
        m['bones'].append(dict(name=nm(x,o),T=[F(x,o+16+4*k) for k in range(3)],E=[F(x,o+32+4*k) for k in range(3)],
                               parent=struct.unpack_from('>i',x,o+48)[0],raw=x[o:o+80]))
    tp=U(x,44)+8
    m['tex']=[nm(x,tp+16*k).lower() for k in range(nt)]
    gp=U(x,48)+8
    m['groups']=[nm(x,gp+32*k) for k in range(U(x,52))]
    m['shapes']=[]
    if not older and U(x,72)<1000:
        sp=U(x,76)+8; m['shapes']=[nm(x,sp+16*k) for k in range(U(x,72))]
    pal=None
    if not older:
        sp=U(x,84)+8; pn=U(x,sp); po=U(x,sp+4)+8
        pal=[U(x,po+4*i) for i in range(pn)]
    m['palette']=pal
    for i in range(count):
        o=bas+184*i
        w=[U(x,o+4*k) for k in range(46)]
        n=w[0]; slots=w[23]
        vp=w[26]+8; wp=w[27]+8; uvp=w[28]+8; ip=w[39]+8
        real=U(x,vp)+8
        nblk=max(1,(real-vp)//4) if real>=vp+4 else 1
        blocks=[U(x,vp+4*k)+8 for k in range(nblk)]
        p=dict(i=i,n=n,slots=slots,w=w,blocks=len(blocks),shader=nm(x,o+124),group=m['groups'][w[24]] if w[24]<len(m['groups']) else '?',
               two=bool(w[41]&0x80),textures={},nstrips=0)
        # first vertex sample
        p['v0']=[F(x,blocks[0]+4*c) for c in range(6)]
        first=U(x,ip+8)+8
        ns=max(1,(first-ip)//12); p['nstrips']=ns
        p['prims']=[(x[ip+12*j],U(x,ip+12*j+4)) for j in range(ns)]
        for k in range(w[37]):
            pp=U(x,w[38]+8+4*k)+8
            if struct.unpack_from('>H',x,pp+16)[0]!=15: continue
            ti=struct.unpack_from('>i',x,pp+20)[0]
            if 0<=ti<nt: p['textures'][nm(x,pp)]=m['tex'][ti]
        m['meshes'].append(p)
    return m

# ---------- geometry helpers (added for the port) ----------
import numpy as np
def euler_matrix(e):
    o=np.eye(3)
    for ax in range(3):
        c,s=np.cos(e[ax]),np.sin(e[ax])
        R=[np.array([[1,0,0],[0,c,s],[0,-s,c]]),np.array([[c,0,-s],[0,1,0],[s,0,c]]),np.array([[c,s,0],[-s,c,0],[0,0,1]])][ax]
        o=o@R
    return o
def world_mats(bones):
    W=[None]*len(bones)
    def get(i):
        if W[i] is not None: return W[i]
        chain=[]; j=i                                       # (a bone may be listed before its parent: walk up first, then multiply down)
        while j>=0 and W[j] is None and len(chain)<=len(bones): chain.append(j); j=bones[j]['parent']
        base=W[j] if (j>=0 and W[j] is not None) else None
        for k in reversed(chain):
            b=bones[k]; M=np.eye(4); M[:3,:3]=euler_matrix(b['E']); M[3,:3]=b['T']
            W[k]=M if base is None else M@base; base=W[k]
        return W[i]
    for i in range(len(bones)): get(i)
    return W
def mesh_arrays(x,m,i):
    """positions, normals, uv, bone indices (skeleton ids), weights, tris for mesh i of parsed model m"""
    p=m['meshes'][i]; w=p['w']; n=p['n']; slots=p['slots']
    vp=w[26]+8; wp=w[27]+8; uvp=w[28]+8; ip=w[39]+8
    blk0=U(x,vp)+8
    vb=np.frombuffer(x,dtype='>f4',count=7*n,offset=blk0).reshape(n,7)
    pos=vb[:,:3].astype(np.float64); nrm=-vb[:,3:6].astype(np.float64)
    uv=np.frombuffer(x,dtype='>f4',count=2*n,offset=uvp).reshape(n,2).astype(np.float64)
    skin=m['palette']; two=p['two']
    raw=np.frombuffer(x,dtype='u1',count=8*n*slots,offset=wp).reshape(n,slots,8)
    idx=(raw[:,:,0].astype(int)*256+raw[:,:,1]) if two else raw[:,:,0].astype(int)
    wt=np.frombuffer(x,dtype='>f4',count=n*slots,offset=wp).reshape(n,slots,2)[:,:,1] if False else \
       np.ascontiguousarray(raw[:,:,4:8]).view('>f4').reshape(n,slots)
    empty=65535 if two else 255
    pal=np.array(skin+[0])
    bone=np.where((idx!=empty)&(idx<len(skin)),pal[np.minimum(idx,len(skin))],0)
    wt=np.where((idx!=empty)&(idx<len(skin))&(wt>0),wt,0)
    return pos,nrm,uv,bone,wt
