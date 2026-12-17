"""WWE 2K26 .mcd reader (python port of PortIT Mcd.cs, version 0x2F / 0x29 / 0x28)."""
import struct, numpy as np

BYTES={'R32_G32_B32_A32':16,'R32_G32_B32':12,'R32_G32':8,'R16_G16_B16_A16':8,'R32':4,'R8_G8_B8_A8':4,'R16_G16':4,
       'R10_G10_B10_A2':4,'R11_G11_B10':4,'R8_G8':2,'R16':2,'R8':1,'A8':1}
FMT={('R32_G32_B32','float'):('<f4',3),('R32_G32','float'):('<f4',2),('R32','uint'):('<u4',1),('R8','snorm'):('i1',1),
     ('R8_G8_B8_A8','unorm'):('u1',4),('R32_G32_B32_A32','float'):('<f4',4),('R16_G16','float'):('<f2',2),('R16_G16_B16_A16','float'):('<f2',4)}
INT={('R8_G8_B8_A8','snorm'):('i1',4),('R8_G8_B8_A8','uint'):('u1',4),('R8_G8_B8_A8','sint'):('i1',4),
     ('R16_G16_B16_A16','uint'):('<u2',4),('R16_G16_B16_A16','snorm'):('<i2',4),('R16_G16_B16_A16','unorm'):('<u2',4),
     ('R16_G16','snorm'):('<i2',2),('R16_G16','unorm'):('<u2',2),('R8','unorm'):('u1',1),('R8','uint'):('u1',1)}
A4=lambda x:(x+3)&~3

class Mcd:
    def __init__(s,path):
        s.raw=r=open(path,'rb').read(); s.path=path
        u32=lambda o:struct.unpack_from('<I',r,o)[0]; u16=lambda o:struct.unpack_from('<H',r,o)[0]
        f32=lambda o:struct.unpack_from('<f',r,o)[0]
        s.u32,s.u16,s.f32=u32,u16,f32
        mdl=r.find(b'MDL!MDL!'); p=mdl+4 if mdl>=0 else (0 if r[:4]==b'MDL!' else -1)
        if p<0: raise ValueError('no MDL!')
        s.version=u32(p+4); assert s.version>=0x28,hex(s.version)
        s.bbox=[f32(p+12+4*i) for i in range(6)]
        q=p+36; s.chunks={}
        while q+8<=len(r):
            tag=r[q:q+4].decode('latin1'); size=u32(q+4)
            if tag=='END!':break
            s.chunks.setdefault(tag,q); q+=8+size
        t=s.chunks['TEXT']; cnt=u32(t+8); b0=t+12+4*cnt; s.strings=[]
        for i in range(cnt):
            a=b0+u32(t+12+4*i); e=r.index(b'\0',a); s.strings.append(r[a:e].decode('latin1'))
        s._bones(s.chunks.get('BONE',-1)); s._objects(s.chunks.get('MTL!',-1)); s._meshes(s.chunks['MBfD']); s._lods(s.chunks.get('LODs',-1))
    def S(s,i): return s.strings[i] if 0<=i<len(s.strings) else '#%d'%i
    def _bones(s,p):
        r=s.raw; n=s.u32(p+16); q=p+24; s.bones=[]
        for i in range(n):
            b=dict(name=s.S(s.u16(q)),parent=struct.unpack_from('<h',r,q+2)[0],
                   T=[s.f32(q+4+4*c) for c in range(3)],E=[s.f32(q+16+4*c) for c in range(3)],
                   flag=r[q+28],jiggle=struct.unpack_from('<i',r,q+29)[0])
            q+=33
            if b['jiggle']!=-1: q+=32
            s.bones.append(b)
    def _objects(s,p):
        s.objects=[]
        if p<0:return
        for i in range(s.u32(p+8)):
            s.objects.append((s.S(s.u16(p+12+6*i)),s.u32(p+14+6*i)))
    def _stream(s,q,n):
        sem=s.S(s.u16(q+12)); fmt=s.S(s.u16(q+14)); typ=s.S(s.u16(q+16)); d=A4(q+20)
        nb=BYTES[fmt]
        if (fmt,typ) in FMT: dt,c=FMT[(fmt,typ)]
        elif (fmt,typ) in INT: dt,c=INT[(fmt,typ)]
        else: dt,c='u1',nb
        a=np.frombuffer(s.raw,dtype=np.dtype(dt),count=n*c,offset=d).reshape(n,c)
        if (fmt,typ) in INT and sem in ('POSITION','NORMAL','TANGENT','TEXCOORD'):
            sc={'i1':127.,'<i2':32767.,'u1':255.}.get(dt,65535.); keep=3 if sem!='TEXCOORD' else 2
            a=a[:,:keep].astype(np.float32)/np.float32(sc)
        return dict(sem=sem,fmt=fmt,typ=typ,a=a), A4(d+n*nb)
    def _meshes(s,p):
        r=s.raw; nm=s.u32(p+8); q=p+12; head=48; s.meshes=[]
        for k in range(nm):
            mb=dict(material=s.S(s.u32(q)),streams=[])
            mb['bbox']=[s.f32(q+head-32+4*i) for i in range(6)]
            n=s.u32(q+head-8); ns=s.u32(q+head-4); mb['n']=n; q+=head
            for j in range(ns):
                st,q=s._stream(q,n); mb['streams'].append(st)
            inf=s.u16(q+2); mb['inf']=inf
            mb['sb']=np.frombuffer(r,dtype='<u2',count=n*inf,offset=q+4).reshape(n,inf).copy()
            q=A4(q+4+2*n*inf)
            mb['sw']=(np.frombuffer(r,dtype='u1',count=n*inf,offset=q).reshape(n,inf)/255.0)
            q=A4(q+n*inf)
            mb['remap']=np.frombuffer(r,dtype='<u4',count=n,offset=q); q+=4*n
            nsh=s.u32(q); names=[s.S(s.u16(q+4+2*i)) for i in range(nsh)]; q=A4(q+4+2*nsh)
            mb['shapes']=[]
            if nsh>0:
                nv=s.u32(q); dsize=s.u32(q+28); q+=32+dsize   # morph data skipped here (face rebuilt on 2K19 side)
                mb['shape_names']=names
            e=r.index(b'ENDM',q); q=e+8
            s.meshes.append(mb)
    def _lods(s,p):
        r=s.raw; nl=s.u32(p+8); q=p+12; s.lods=[]
        for _ in range(nl):
            nm=s.u32(q); q+=4; row=[]
            for _ in range(nm):
                mesh=s.u16(q); n=s.u32(q+2); isz=4 if s.meshes[mesh]['n']>65535 else 2
                idx=np.frombuffer(r,dtype='<u4' if isz==4 else '<u2',count=n,offset=q+6)
                tri=idx[:n//3*3].reshape(-1,3)[:,[1,0,2]].astype(np.int64)
                q=A4(q+6+isz*n); nsub=s.u32(q)
                # sub-mesh records: 16 bytes + 4 spare bytes (2K26) or 12 bytes (2K25 / older); pick whichever ends on the ENDM marker
                for rec, pad in ((16, 4), (12, 0)):
                    e = q + 4 + rec * nsub + pad
                    if r[e:e + 4] == b'ENDM': break
                else: raise AssertionError('bad LOD sub-mesh table')
                subs=[tuple(s.u32(q+4+rec*i+4*c) for c in range(rec//4)) + (0,) * (4 - rec // 4) for i in range(nsub)]
                q=e+8
                row.append(dict(mesh=mesh,tri=tri,subs=subs))
            s.lods.append(row)
    def stream(s,k,sem):
        for st in s.meshes[k]['streams']:
            if st['sem']==sem: return st['a']
    def obj_of(s,k,lod=0):
        subs=[x for x in s.lods[lod][k]['subs'] if x[0]<len(s.objects)] if k<len(s.lods[lod]) else []
        if not subs: return ''
        b=max(subs,key=lambda x:x[2]); return s.objects[b[0]][0].replace(':skinned','')
