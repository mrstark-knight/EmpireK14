"""Transfer 2K26 skin weights onto the 2K19 skeleton.
 per vertex: bones with a same-name 2K19 bone keep their weight; if more than EXACT_MIN of the weight sits on
 2K26-only bones (H_ muscle helpers, teeth...), the vertex is skinned by surface transfer from the nearest
 2K19 reference vertices (Zilla Fatu's own head/body, which already carry the 2K19 helper-bone weights)."""
import numpy as np
from scipy.spatial import cKDTree
EXACT_MIN=0.98

def bone_map(bones26, names19):
    idx19={n:i for i,n in enumerate(names19)}
    exact=np.zeros(len(bones26),bool); mp=np.zeros(len(bones26),int)
    for i,b in enumerate(bones26):
        j=i; 
        if b['name'] in idx19: exact[i]=True
        while j>=0 and bones26[j]['name'] not in idx19: j=bones26[j]['parent']
        mp[i]=idx19[bones26[j]['name']] if j>=0 else idx19['J_Hips']
    return mp,exact

def topk(bones,wts,k):
    """bones,wts: [n,m] -> merged duplicates, top k by weight, renormalised -> [n,k]"""
    n=len(bones); ob=np.zeros((n,k),int); ow=np.zeros((n,k))
    for v in range(n):
        d={}
        for b,w in zip(bones[v],wts[v]):
            if w>0: d[b]=d.get(b,0)+w
        it=sorted(d.items(),key=lambda t:-t[1])[:k]; s=sum(w for _,w in it)
        if s<=0: it=[(1,1.0)]; s=1.0   # J_Hips
        for j,(b,w) in enumerate(it): ob[v,j]=b; ow[v,j]=w/s
    return ob,ow

def surface_weights(pos, ref_pos, ref_bone, ref_w, knn=4):
    tree=cKDTree(ref_pos); d,ix=tree.query(pos,k=knn)
    inv=1.0/np.maximum(d,1e-4)**2; inv/=inv.sum(1,keepdims=True)
    n=len(pos); B=ref_bone[ix].reshape(n,-1); W=(ref_w[ix]*inv[:,:,None]).reshape(n,-1)
    return B,W,d[:,0]

def transfer_mesh(pos, sb, sw, bones26, names19, ref, slots=7, near=0.5, far=2.5):
    """final = (1-a)*ancestor-mapped + a*surface, a = (share of weight on 2K26-only bones) * closeness to the 2K19 skin"""
    mp,exact=bone_map(bones26,names19)
    sb=sb.astype(int); tot=np.maximum(sw.sum(1),1e-9)
    f=1.0-(sw*exact[sb]).sum(1)/tot                      # unmapped share per vertex
    B,W,d=surface_weights(pos,*ref)                      # nearest 2K19 reference vertices for every vertex
    alpha=f*np.clip(1.0-(d-near)/(far-near),0,1)
    n=len(pos); db=mp[sb]
    allb=np.concatenate([db,B],1); allw=np.concatenate([sw/tot[:,None]*(1-alpha)[:,None],W/np.maximum(W.sum(1,keepdims=True),1e-9)*alpha[:,None]],1)
    ob,ow=topk(allb,allw,slots)
    return ob,ow,alpha,d,f
