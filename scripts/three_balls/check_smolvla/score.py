"""Scores test_text.py output. chance = 1/3 (pairs: 1/2)."""
import sys,numpy as np
g=np.load(__file__.replace('score.py','geom.npz')); T,tgt,b,S,A,on,an,gr=[g[k] for k in ('T','tgt','b','S','A','on','an','grasp')]; N=len(tgt); K=np.arange(N); CN=['half','onset','moving']; F=[lambda i:15,lambda i:max(on[i]-1,0),lambda i:on[i]+15]
fit=np.arange(50,N); grp=np.where(K<73,K,1000+(K-73)//3)
def dec(q):
    E=np.array([A[min(b[i]+F[q](i)+49,b[i+1]-1),:5] for i in fit]); X=np.c_[E,np.ones(len(fit))]; Y=np.array([T[i,tgt[i]] for i in fit]); W={}
    for i in K: m=grp[fit]!=grp[i]; W[i]=np.linalg.solve(X[m].T@X[m]+np.eye(6),X[m].T@Y[m])
    return W,np.array([np.linalg.norm(T[i]-X[n]@W[i],axis=1).argmin()==tgt[i] for n,i in enumerate(fit)])
path={i:S[b[i]+on[i]:b[i]+int(gr[i]*30),:5] for i in fit}
f=lambda v:'/'.join('%.2f'%x if x==x else ' -  ' for x in v)
D=[dec(q) for q in range(3)]
for q in range(3): print(f'CEILING {CN[q]:7} ball decoded from the recorded human motion itself: {D[q][1].mean():.2f}')
for fn in sys.argv[1:]:
    z=np.load(fn); P,Ls=z['P'],z['Ls']; print('=====',fn.split('/')[-1])
    for q in range(3):
        for nm,idx in (('seen 50-144',K[50:]),('NOT trained 0-49',K[:50])):
            idx=idx[np.isfinite(P[q,idx,0,0,0,0])]
            if not len(idx): continue
            E=P[q,idx][:,:,:,49,:5]; hit=np.zeros(E.shape[:3]); pth=np.full(E.shape[:3],np.nan); pr=[]; mv=np.abs(E-S[[b[i]+F[q](i) for i in idx]][:,None,None,:5]).max(-1)
            for n,i in enumerate(idx):
                W=D[q][0][i]; p=np.concatenate([E[n],np.ones(E[n].shape[:-1]+(1,))],-1)@W; d=np.linalg.norm(p[:,:,None]-T[i][None,None],axis=-1); hit[n]=d.argmin(-1)==np.arange(3)[:,None]
                if i>=73:
                    s=73+3*((i-73)//3); r={int(tgt[j]):path[j] for j in range(s,s+3)}
                    dd=np.stack([np.linalg.norm(E[n][:,:,None]-r[c][None,None],axis=-1).min(-1) for c in range(3)],-1); pth[n]=dd.argmin(-1)==np.arange(3)[:,None]
                pan=E[n][:,:,0]
                for c1 in range(3):
                    for c2 in range(c1):
                        if abs(an[i,c1]-an[i,c2])>=5: pr+=list(((pan[c1]<pan[c2])==(an[i,c1]>an[i,c2])).astype(float))
            boot=np.random.default_rng(0); hs=hit.mean((1,2)); ci=np.percentile([hs[boot.integers(0,len(hs),len(hs))].mean() for _ in range(2000)],[2.5,97.5])
            tx=np.abs(E[:,[0,0,1]]-E[:,[1,2,2]]).mean(); sd=E.std(2).mean()
            print(f'{CN[q]:7}{nm:17} n {len(idx)} | nearest ball {hit.mean():.2f} [{ci[0]:.2f},{ci[1]:.2f}] P/B/G {f(hit.mean((0,2)))} | same-layout path {np.nanmean(pth) if (idx>=73).any() else np.nan:.2f} P/B/G {f(np.nanmean(pth[idx>=73],(0,2))) if (idx>=73).any() else "-"} | pan order of two texts {np.mean(pr):.2f} (n {len(pr)}) | recorded motion fits its own text best {(Ls[q,idx].argmin(1)==tgt[idx]).mean():.2f} P/B/G {f([ (Ls[q,idx].argmin(1)==tgt[idx])[tgt[idx]==c].mean() if (tgt[idx]==c).any() else np.nan for c in range(3)])} | moves>3 {(mv>3).mean():.2f} text diff {tx:.2f} seed sd {sd:.2f}')
