from functools import lru_cache
from itertools import product

import numpy as np


def trial(n, seed, mode):
    rng = np.random.default_rng(seed)
    d, p = 8, 6
    k, v = rng.normal(size=(2,n,d))
    if mode == 1: k[:] = k[0]
    if mode == 2: v[:] = v[0]
    q = rng.normal(size=(p,d)) * (12 if mode == 3 else 1)
    mass = rng.integers(1,9,size=n)
    shift = (q @ k.T / np.sqrt(d)).max(1)
    nodes, ch, cost, inc, residual = {}, {}, {}, {}, {}
    def build(i,j):
        u = i,j
        w = mass[i:j]
        a = np.average(k[i:j],0,weights=w)
        b = np.average(v[i:j],0,weights=w)
        e = np.exp(q@a/np.sqrt(d)-shift)
        nodes[u] = (w.sum(), b, e)
        if j-i > 1:
            h = (i+j)//2
            ch[u] = build(i,h), build(h,j)
        return u
    root = build(0,n)
    def NZ(cut):
        z = np.zeros(p)
        num = np.zeros((p,d))
        for u in cut:
            m,b,e = nodes[u]
            z += m*e
            num += (m*e)[:,None]*b
        return num,z
    num,z = NZ([(i,i+1) for i in range(n)])
    D = 2*np.linalg.norm(v,axis=1).max()
    for u,(m,b,e) in reversed(nodes.items()):
        if u not in ch:
            cost[u] = np.zeros(p)
            residual[u] = np.zeros((p,d)),np.zeros(p)
            continue
        l,r = ch[u]
        x,a,f = nodes[l]
        y,c,g = nodes[r]
        dz = x*f+y*g-m*e
        R = x*y/m*(f-g)[:,None]*(a-c)
        dn = dz[:,None]*b + R
        direct = NZ([l,r])[0]-NZ([u])[0]
        assert np.allclose(dn,direct,atol=1e-10) and dz.min()>-1e-10
        inc[u] = (D*dz.clip(0)+np.linalg.norm(R,axis=1))/z
        cost[u] = cost[l]+cost[r]+inc[u]
        residual[u] = (residual[l][0]+residual[r][0]+dn,
                       residual[l][1]+residual[r][1]+dz)
    @lru_cache(None)
    def cuts(u):
        out = [(u,)]
        if u in ch:
            l,r = ch[u]
            out += [a+b for a,b in product(cuts(l),cuts(r))]
        return out
    @lru_cache(None)
    def dp(u,m):
        if m==1: return cost[u].mean(),(u,)
        l,r = ch[u]
        candidates=[]
        for j in range(max(1,m-r[1]+r[0]),min(m-1,l[1]-l[0])+1):
            a,x = dp(l,j)
            b,y = dp(r,m-j)
            candidates.append((a+b,x+y))
        return min(candidates)
    opt = np.full(n+1,np.inf)
    for cut in cuts(root):
        val = sum(cost[u] for u in cut)
        a,b = NZ(cut)
        err = num/z[:,None]-a/b[:,None]
        exact = sum(residual[u][0]-residual[u][1][:,None]*(a/b[:,None])
                    for u in cut)/z[:,None]
        assert np.allclose(err,exact,atol=1e-10)
        assert (np.linalg.norm(err,axis=1)<=val+1e-10).all()
        opt[len(cut)] = min(opt[len(cut)],val.mean())
    gaps=[]
    def dual(u,lam):
        single = (cost[u].mean()+lam,(u,))
        if u not in ch: return single
        l,r = ch[u]
        a,x = dual(l,lam)
        b,y = dual(r,lam)
        return min(single,(a+b,x+y),key=lambda item:item[0])
    def repair(m):
        lo,hi = 0.,cost[root].mean()+1.
        front = [root]
        lower = 0.
        for _ in range(12):
            obj,chosen = dual(root,(lo+hi)/2)
            lam = (lo+hi)/2
            lower = max(lower,obj-lam*m)
            if len(chosen)>m:
                lo=lam
            else:
                hi=lam
                front=list(chosen)
                if len(front)==m: break
        while len(front)<m:
            u=max((u for u in front if u in ch),
                  key=lambda u:(inc[u].mean(),-u[0]))
            front.remove(u)
            front.extend(ch[u])
        assert tuple(sorted(front)) in cuts(root)
        return sum(cost[u].mean() for u in front),lower
    misses=0
    for m in range(1,n+1):
        best,cut = dp(root,m)
        assert len(cut)==m and abs(best-opt[m])<1e-10
        front = [root]
        while len(front)<m:
            u = max((u for u in front if u in ch),
                    key=lambda u:(inc[u].mean(),-u[0]))
            front.remove(u)
            front.extend(ch[u])
        gap = sum(cost[u].mean() for u in front)-best
        assert gap>=-1e-10
        gaps.append(gap)
        approx,lb = repair(m)
        assert lb<=best+1e-10 and best<=approx+1e-10
        misses+=int(approx>best+1e-10)
    return len(cuts(root))*p, len(gaps), sum(x>1e-10 for x in gaps),misses

if __name__=="__main__":
    runs=[trial(n,1000*mode+seed,mode) for n in (3,5,8,11,16)
          for mode in range(4) for seed in range(10)]
    print("trees, query-cuts, budgets, greedy-suboptimal, dual-suboptimal:",len(runs),*np.sum(runs,0))
