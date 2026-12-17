"""Texture helpers: 2K19 texture member table + DDS conversion (DXT1/DXT5 for 2K19, BC7/BC5/... read via Pillow)."""
import struct, io
import numpy as np
from PIL import Image

# ---------------------------------------------------------------- texture member table
def parse_table(blob, with_tags=False):
    """texture member -> (12 header bytes, [(name, dds bytes)]) ; with_tags also returns {name: 4-byte type tag ('dds\\0' / 'DDS\\0')}"""
    n=struct.unpack_from('<I',blob,0)[0]; T=[]; tags={}
    for k in range(n):
        r=16+32*k; nm=blob[r:r+16].split(b'\0')[0].decode('latin1'); size,off=struct.unpack_from('<II',blob,r+20)
        T.append((nm,blob[off:off+size])); tags[nm]=bytes(blob[r+16:r+20])
    return (blob[4:16],T,tags) if with_tags else (blob[4:16],T)
def build_table(head12,T,tags=None):
    n=len(T); off=16+32*n; recs=bytearray(); data=bytearray(); tags=tags or {}
    for nm,b in T:
        nb=nm.encode('latin1')[:15]; recs+=nb+b'\0'*(16-len(nb))+tags.get(nm,b'dds\0')+struct.pack('<III',len(b),off+len(data),0); data+=b
    return struct.pack('<I',n)+head12+bytes(recs)+bytes(data)
def is_texture_member(b): return len(b)>48 and b[32:35].lower()==b'dds' and b[35]==0 and 0<struct.unpack_from('<I',b,0)[0]<5000

# ---------------------------------------------------------------- DDS plumbing
def dds_info(dds):
    h,w,_,_,mips=struct.unpack_from('<5I',dds,12); return w,h,max(1,mips),dds[84:88]
def _hdr(w,h,fourcc,linear,mips=1):
    f=bytearray(128); f[0:4]=b'DDS '; struct.pack_into('<I',f,4,124); struct.pack_into('<I',f,8,0x1007|0x80000|(0x20000 if mips>1 else 0))   # CAPS|HEIGHT|WIDTH|PIXELFORMAT|LINEARSIZE(|MIPMAPCOUNT)
    struct.pack_into('<III',f,12,h,w,linear); struct.pack_into('<I',f,24,1); struct.pack_into('<I',f,28,mips); struct.pack_into('<I',f,76,32); struct.pack_into('<I',f,80,4)
    f[84:88]=fourcc; struct.pack_into('<I',f,108,0x1000|(0x400008 if mips>1 else 0)); return bytes(f)
def dxt_slice(dds,max_dim,keep_mips=True):
    """DXT1/3/5 DDS (any mip chain) -> the level no larger than max_dim (and its smaller mips), no re-compression"""
    w,h,mips,fcc=dds_info(dds); bpb=8 if fcc==b'DXT1' else 16; off=128
    for lv in range(mips):
        lw,lh=max(1,w>>lv),max(1,h>>lv); sz=max(1,(lw+3)//4)*max(1,(lh+3)//4)*bpb
        if max(lw,lh)<=max_dim:
            if keep_mips: return _hdr(lw,lh,fcc,sz,mips-lv)+dds[off:],(lw,lh)
            return _hdr(lw,lh,fcc,sz)+dds[off:off+sz],(lw,lh)
        off+=sz
    raise ValueError('texture smaller than expected')

# ---------------------------------------------------------------- encoders (Pillow, with a numpy fallback)
def _bc1_np(rgb, alpha=None):
    """BC1 encoder. With `alpha`, texels below 128 become transparent (3-colour mode, index 3) - the 1-bit alpha the game's hair cards use."""
    h,w,_=rgb.shape; bw,bh=w//4,h//4
    blk=rgb[:bh*4,:bw*4].reshape(bh,4,bw,4,3).transpose(0,2,1,3,4).reshape(-1,16,3).astype(np.float32)
    if alpha is not None: op=(alpha[:bh*4,:bw*4].reshape(bh,4,bw,4).transpose(0,2,1,3).reshape(-1,16)>=128)
    else: op=np.ones(blk.shape[:2],bool)
    anyt=~op.all(1); allt=~op.any(1)
    mx=np.where(op[:,:,None],blk,-1.0).max(1); mn=np.where(op[:,:,None],blk,999.0).min(1); mx[allt]=0; mn[allt]=0
    inset=(mx-mn)/16.0; mx=mx-inset; mn=mn+inset
    def q565(c): c=np.clip(np.rint(c),0,255); return ((c[:,0].astype(np.uint16)>>3)<<11)|((c[:,1].astype(np.uint16)>>2)<<5)|(c[:,2].astype(np.uint16)>>3)
    def dq(c): return np.stack([((c>>11)&31)*255/31.0,((c>>5)&63)*255/63.0,(c&31)*255/31.0],1)
    def assign(c0, c1):
        swap=np.where(anyt,c0>c1,c0<c1); c0,c1=np.where(swap,c1,c0),np.where(swap,c0,c1)
        p0,p1=dq(c0),dq(c1); pal4=np.stack([p0,p1,(2*p0+p1)/3,(p0+2*p1)/3],1); pal3=np.stack([p0,p1,(p0+p1)/2,p0+1e4],1)
        pal=np.where(anyt[:,None,None],pal3,pal4); d=((blk[:,:,None,:]-pal[:,None,:,:])**2).sum(3)
        idx=d.argmin(2).astype(np.uint32); err=np.take_along_axis(d,idx[:,:,None].astype(np.int64),2)[:,:,0]
        err=np.where(op,err,0).sum(1); idx[(c0==c1)&~anyt]=0; idx[~op]=3
        return c0,c1,idx,err
    c0,c1,idx,err=assign(q565(mx),q565(mn))
    # least-squares refinement of the two end colours (opaque 4-colour blocks): solve for the colours that best fit the current index assignment, keep a block's change only if its error drops
    al=np.array([1.0,0.0,2/3,1/3],np.float32)
    for _ in range(3):
        a_=al[idx.astype(np.int64)]; b_=1-a_; saa=(a_*a_).sum(1); sbb=(b_*b_).sum(1); sab=(a_*b_).sum(1); det=saa*sbb-sab*sab
        ok=(det>1e-3)&~anyt
        axs=(a_[:,:,None]*blk).sum(1); bxs=(b_[:,:,None]*blk).sum(1); dd=np.where(ok,det,1.0)[:,None]
        e0=(sbb[:,None]*axs-sab[:,None]*bxs)/dd; e1=(saa[:,None]*bxs-sab[:,None]*axs)/dd
        n0,n1,nidx,nerr=assign(np.where(ok,q565(e0),c0),np.where(ok,q565(e1),c1)); better=ok&(nerr<err)
        c0=np.where(better,n0,c0); c1=np.where(better,n1,c1); idx=np.where(better[:,None],nidx,idx); err=np.where(better,nerr,err)
    bits=np.zeros(len(blk),np.uint32)
    for i in range(16): bits|=idx[:,i]<<(2*i)
    out=np.zeros((len(blk),2),'<u4'); out[:,0]=c0.astype(np.uint32)|(c1.astype(np.uint32)<<16); out[:,1]=bits
    return out.tobytes()
def _bc3_alpha_np(a):
    h,w=a.shape; bw,bh=w//4,h//4; blk=a[:bh*4,:bw*4].reshape(bh,4,bw,4).transpose(0,2,1,3).reshape(-1,16).astype(np.float32)
    a0=blk.max(1); a1=blk.min(1); pal=np.stack([a0+(a1-a0)*k/7.0 for k in range(8)],1)       # a0>a1: 8-value mode
    idx=np.abs(blk[:,:,None]-pal[:,None,:]).argmin(2).astype(np.uint64); bits=np.zeros(len(blk),np.uint64)
    for i in range(16): bits|=idx[:,i]<<np.uint64(3*i)
    out=np.zeros((len(blk),8),np.uint8); out[:,0]=a0.astype(np.uint8); out[:,1]=a1.astype(np.uint8)
    for k in range(6): out[:,2+k]=((bits>>np.uint64(8*k))&np.uint64(255)).astype(np.uint8)
    return out
def encode(img,fmt='DXT1'):
    """PIL image -> DDS bytes (DXT1 or DXT5). Uses Pillow when it can write DXT, otherwise a built-in encoder."""
    img=img.convert('RGBA'); w,h=img.size
    punch=fmt=='DXT1' and int(np.asarray(img)[...,3].min())<128                           # 1-bit alpha (hair cards): Pillow's DXT1 writer drops it
    try:
        if punch: raise ValueError('punch-through alpha')
        o=io.BytesIO(); img.save(o,format='DDS',pixel_format=fmt); raw=o.getvalue()[128:]
        # older Pillow builds (Android) ignore pixel_format and write uncompressed RGBA: only trust the result when it is really DXT-sized
        if len(raw)!=((w+3)//4)*((h+3)//4)*(8 if fmt=='DXT1' else 16) or o.getvalue()[84:88]!=fmt.encode(): raise ValueError('Pillow wrote no DXT')
        return _hdr(w,h,fmt.encode(),len(raw))+raw                       # Pillow's header carries a pitch, not the linear size the game's files have
    except Exception: pass
    W,H=(w+3)//4*4,(h+3)//4*4
    if (W,H)!=(w,h): img=img.resize((W,H))
    a=np.asarray(img); col=_bc1_np(a[...,:3],a[...,3] if punch else None)
    if fmt=='DXT1': return _hdr(W,H,b'DXT1',len(col))+col
    al=_bc3_alpha_np(a[...,3]); c=np.frombuffer(col,np.uint8).reshape(-1,8)
    return _hdr(W,H,b'DXT5',len(c)*16)+np.concatenate([al,c],1).tobytes()
def _coverage_boost(a,target):
    """keep `target` of the texels opaque: the strongest ones become 255 (robust to the DXT5 alpha quantiser), the rest keep their value"""
    thr=max(1.0,float(np.quantile(a,1.0-target))) if target>0 else 256.0
    return np.where(a>=thr,255.0,a)
def encode_mips(img,fmt='DXT1',mips=True,coverage_cutoff=None):
    """PIL image -> DDS bytes with a full mip chain (levels smaller than 4x4 are single mean-colour blocks, as DXT needs whole blocks).
    coverage_cutoff (0..1, DXT5): keep the fraction of texels above that alpha constant down the chain, so thin alpha-tested strands do not fade out at distance."""
    """PIL image -> DDS bytes with a full mip chain (levels smaller than 4x4 are single mean-colour blocks, as DXT needs whole blocks)"""
    img=img.convert('RGBA'); w,h=img.size
    first=encode(img,fmt)
    if not mips: return first
    W,H=(w+3)//4*4,(h+3)//4*4; hdr=first[:128]; body=[first[128:]]; cur=img; n=1
    cov0=float((np.asarray(img)[...,3]>(coverage_cutoff or 0.5)*255).mean()) if coverage_cutoff else 0.0
    while max(w,h)>1:
        w,h=max(1,w//2),max(1,h//2); n+=1
        if min(w,h)>=4:
            cur=cur.resize((w,h),Image.BOX); lv=cur
            if coverage_cutoff:
                arr=np.asarray(cur).copy(); arr[...,3]=_coverage_boost(arr[...,3].astype(np.float32),cov0).astype(np.uint8); lv=Image.fromarray(arr,'RGBA')
            body.append(encode(lv,fmt)[128:])
        else:
            mean=tuple(int(v) for v in np.asarray(cur.resize((1,1),Image.BOX))[0,0]); body.append(encode(Image.new('RGBA',(4,4),mean),fmt)[128:])
    fcc=bytes(hdr[84:88]); lin=struct.unpack_from('<I',hdr,20)[0]
    return _hdr(W,H,fcc,lin,n)+b''.join(body)
def decode(dds):
    im=Image.open(io.BytesIO(dds)); im.load(); return im.convert('RGBA')

# ---------------------------------------------------------------- 2K26 -> 2K19 conversions
def color_2k19(dds,max_dim=2048,prefer=None):
    """colour/diffuse map -> DXT1/DXT5 DDS no larger than max_dim. DXT sources are only sliced (no quality loss)."""
    w,h,mips,fcc=dds_info(dds)
    if fcc in (b'DXT1',b'DXT5',b'DXT3') and (prefer is None or prefer.encode()==fcc): return dxt_slice(dds,max_dim)[0]
    im=decode(dds)
    if max(im.size)>max_dim: s=max_dim/max(im.size); im=im.resize((max(4,int(im.size[0]*s)),max(4,int(im.size[1]*s))),Image.LANCZOS)
    a=np.asarray(im)[...,3]; fmt=prefer or ('DXT5' if a.min()<250 and a.max()-a.min()>8 else 'DXT1')
    return encode_mips(im,fmt)
def normal_2k19(dds,max_dim=2048,flip_g=False,target_std=None):
    """2K26 tangent-space normal (BC7 etc.) -> 2K19 style DXT1: x in R, y in G, B = 255.
    target_std>0 scales overly strong maps (fine fabric weaves glitter in 2K19) down to that XY standard deviation."""
    im=decode(dds)
    if max(im.size)>max_dim: s=max_dim/max(im.size); im=im.resize((max(4,int(im.size[0]*s)),max(4,int(im.size[1]*s))),Image.LANCZOS)
    a=np.asarray(im).copy(); strength=1.0
    if target_std:
        xy=a[...,:2].astype(float)-127.5; g=np.sqrt(xy[...,0].std()*xy[...,1].std()); strength=float(np.clip(target_std/max(g,1e-6),0.2,1.0))
        a[...,:2]=np.clip(xy*strength+127.5,0,255).astype(np.uint8)
    if flip_g: a[...,1]=255-a[...,1]
    a[...,2]=255; a[...,3]=255
    return encode_mips(Image.fromarray(a,'RGBA'),'DXT1'),strength
def hair_packed(flow_dds,rai_dds,max_dim=2048,mask_dds=None,thicken=1):
    """2K26 hair maps -> 2K19 'hair_n' style DXT5: R = flow x, G = 0, B = strand id, A = strand mask.
    (2K26 RAI = R root-to-tip, G alpha, B id; flow = BC5 direction. 2K19's own hair_n has the same value ranges in R, B and A.)
    mask_dds: a separate alpha / opacity map, used for the strand mask when there is no RAI map."""
    fl=decode(flow_dds) if flow_dds else None; ra=decode(rai_dds) if rai_dds else None; mk=decode(mask_dds) if mask_dds else None
    ref=ra or mk or fl
    if ref is None: raise ValueError('no hair maps')
    size=ref.size
    if max(size)>max_dim: s=max_dim/max(size); size=(max(4,int(size[0]*s)),max(4,int(size[1]*s)))
    def arr(im): return np.asarray(im.resize(size,Image.LANCZOS))
    a=np.zeros((size[1],size[0],4),np.uint8)
    a[...,0]=arr(fl)[...,0] if fl else 128
    a[...,2]=arr(ra)[...,2] if ra else 128
    if ra: a[...,3]=arr(ra)[...,1]
    elif mk:
        m=arr(mk); a[...,3]=m[...,3] if m[...,3].min()<250 else m[...,:3].mean(2).astype(np.uint8)
    else: a[...,3]=255
    if thicken>0 and a[...,3].min()<250:                          # 2K26 strands are 1-2 texels wide; 2K19's own hair masks are broad clumps
        from PIL import ImageFilter
        a[...,3]=np.asarray(Image.fromarray(a[...,3]).filter(ImageFilter.MaxFilter(2*int(thicken)+1)))
    return encode_mips(Image.fromarray(a,'RGBA'),'DXT5',coverage_cutoff=0.5),size
def bake_vertex_colors(uv,tris,colors,size=1024):
    """rasterise per-vertex colours into UV space (overlapping triangles are averaged, gaps are filled from their neighbours) -> RGB uint8"""
    P=np.asarray(uv,float)*size; acc=np.zeros((size,size,3)); cnt=np.zeros((size,size)); col=np.asarray(colors,float)[:,:3]
    for a,b,c in tris:
        x0,y0=P[a]; x1,y1=P[b]; x2,y2=P[c]
        den=(y1-y2)*(x0-x2)+(x2-x1)*(y0-y2)
        if abs(den)<1e-9: continue
        xmin=int(max(0,np.floor(min(x0,x1,x2)))); xmax=int(min(size-1,np.ceil(max(x0,x1,x2))))
        ymin=int(max(0,np.floor(min(y0,y1,y2)))); ymax=int(min(size-1,np.ceil(max(y0,y1,y2))))
        if xmin>xmax or ymin>ymax: continue
        gx,gy=np.meshgrid(np.arange(xmin,xmax+1)+0.5,np.arange(ymin,ymax+1)+0.5)
        l0=((y1-y2)*(gx-x2)+(x2-x1)*(gy-y2))/den; l1=((y2-y0)*(gx-x2)+(x0-x2)*(gy-y2))/den; l2=1-l0-l1
        m=(l0>=-0.02)&(l1>=-0.02)&(l2>=-0.02)
        if not m.any(): continue
        c3=l0[...,None]*col[a]+l1[...,None]*col[b]+l2[...,None]*col[c]
        acc[ymin:ymax+1,xmin:xmax+1][m]+=c3[m]; cnt[ymin:ymax+1,xmin:xmax+1][m]+=1
    covered=cnt>0; mean=col.mean(0); out=np.where(covered[...,None],acc/np.maximum(cnt,1)[...,None],mean)
    for _ in range(10):                                           # grow the painted area so mip-mapping does not pull in the fill colour
        if covered.all(): break
        s=np.zeros_like(out); n=np.zeros(covered.shape)
        for dy,dx in ((1,0),(-1,0),(0,1),(0,-1)):
            s+=np.roll(out*covered[...,None],(dy,dx),(0,1)); n+=np.roll(covered,(dy,dx),(0,1))
        fill=(~covered)&(n>0); out[fill]=s[fill]/n[fill][:,None]; covered=covered|fill
    return np.clip(out,0,255).astype(np.uint8)
def solid(rgb,size=64): return encode(Image.new('RGBA',(size,size),tuple(rgb)+(255,)),'DXT1')
def selftest():
    """returns (can_write_dxt_with_pillow, can_read_bc7)"""
    w=r=False
    try: o=io.BytesIO(); Image.new('RGBA',(8,8)).save(o,format='DDS',pixel_format='DXT1'); w=True
    except Exception: pass
    return w
