"""Preview scene for WWE 2K14 (X360) packs, built on the 2K26->2K19 viewer's renderer."""
import sys, io, struct
import os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from PIL import Image
import viewer_core as VC
from pac14 import read_pac
U=lambda x,o:struct.unpack_from('>I',x,o)[0]

def parse_tex_container(b):
    n=struct.unpack_from('<I',b,0)[0]; out=[]
    for i in range(n):
        o=0x10+32*i; name=b[o:o+16].split(b'\0')[0].decode(); size,off=struct.unpack_from('<II',b,o+20)
        out.append((name,off,size))
    return out

def decode_dds(b):
    im=Image.open(io.BytesIO(b)); im.load(); return im.convert('RGBA')

def textures_of(sec):
    tex={}
    for m in sec['mem']:
        if m['id'] in (0xa,0xc,0xd,0xe,0xf):
            b=m['data']
            for name,off,size in parse_tex_container(b):
                tex[name.lower()]=b[off:off+size]
    return tex

def jboy_mesh(x,m,i):
    p=m['meshes'][i]; w=p['w']; n=p['n']
    vb=np.frombuffer(x,dtype='>f4',count=7*n,offset=U(x,w[26]+8)+8).reshape(n,7)
    pos=vb[:,:3].astype(float); nrm=vb[:,3:6].astype(float)
    uv=np.frombuffer(x,dtype='>f4',count=2*n,offset=w[28]+8).reshape(n,2).astype(float)
    return pos,nrm,uv

def scene_from_pac14(path_or_bytes, sec_index=0, member_ids=(None,), log=print, tex_size=1024):
    import viewer_core as VC
    d=open(path_or_bytes,'rb').read() if isinstance(path_or_bytes,str) else path_or_bytes
    secs=read_pac(d); sec=secs[sec_index]
    texd=textures_of(sec)
    atlas=None
    if 'color' in texd:
        im=decode_dds(texd['color']).convert('RGB'); atlas=np.asarray(VC._small(im,tex_size))
    import jboy19
    scene=[]
    for mem in sec['mem']:
        if mem['id'] not in member_ids: continue
        x=mem['data']
        m=jboy19.read_jboy(x)
        for i,p in enumerate(m['meshes']):
            pos,nrm,uv=jboy_mesh(x,m,i)
            tris=VC.strip_tris(x,p)
            scene.append(VC.SceneMesh('%s %d: %s %d verts'%(hex(mem['id']) if mem['id'] else 'main',i,p['shader'],p['n']),pos,nrm,uv,tris,atlas,None,(150,120,105),-1,True,p['group']))
    return scene

if __name__=='__main__':
    import glob
    pac=sys.argv[1]; out=sys.argv[2]; yaw=float(sys.argv[3]) if len(sys.argv)>3 else 0
    sc=scene_from_pac14(pac)
    VC.snapshot(sc,out,900,900,yaw,0,1.0,cull=False)
    print('wrote',out,len(sc),'meshes')
