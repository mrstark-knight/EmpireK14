import numpy as np
def stripify(tris):
    """triangle list (consistent winding) -> one degenerate-joined strip, decoded by PortIT/2K19 as (a,b,c) even, (b,a,c) odd"""
    tris=[tuple(int(v) for v in t) for t in tris]; n=len(tris)
    emap={}
    for i,(a,b,c) in enumerate(tris):
        for e in ((a,b),(b,c),(c,a)): emap.setdefault(e,[]).append(i)
    used=[False]*n
    def find(e):
        for j in emap.get(e,()):
            if not used[j]: return j
        return -1
    def third(t,e):
        a,b,c=t
        for r in ((a,b,c),(b,c,a),(c,a,b)):
            if (r[0],r[1])==e: return r[2]
    out=[]
    for s in range(n):
        if used[s]: continue
        best=None
        a,b,c=tris[s]
        for rot in ((a,b,c),(b,c,a),(c,a,b)):
            used[s]=True; got=[s]; p,q,r=rot; verts=[p,q,r]; k=0
            while True:
                e=(r,q) if k%2==0 else (p,r)
                j=find(e)
                if j<0: break
                sv=third(tris[j],e); used[j]=True; got.append(j); verts.append(sv)
                if k%2==0: p,q,r=r,q,sv
                else: p,q,r=p,r,sv
                k+=1
            for j in got: used[j]=False
            if best is None or len(got)>len(best[0]): best=(got,verts)
        for j in best[0]: used[j]=True
        out.append(best[1])
    L=[]
    for sv in out:
        if L:
            L+= [L[-1],sv[0]]
            if len(L)%2==1: L.append(sv[0])
            L.append(sv[0]) if False else None
            # real strip starts at an even index
            L+=sv if False else sv[0:]
        else: L+=sv
    return np.array(L,dtype='>u2')
def decode(idx):
    t=[]
    for k in range(len(idx)-2):
        a,b,c=int(idx[k]),int(idx[k+1]),int(idx[k+2])
        if a==b or b==c or a==c: continue
        t.append((a,b,c) if k%2==0 else (b,a,c))
    return t
if __name__=='__main__':
    import random
    from collections import Counter
    g=[(i,i+1,i+2) for i in range(0,300,1)]
    random.seed(1); g=[tuple(random.sample(range(60),3)) for _ in range(200)]
    s=stripify(g); d=decode(s)
    norm=lambda t:min((t,(t[1],t[2],t[0]),(t[2],t[0],t[1])))
    print(len(g),len(d),Counter(map(norm,g))==Counter(map(norm,d)),len(s))
