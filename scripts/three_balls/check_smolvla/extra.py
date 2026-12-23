"""CPU only: does the text override the image? plus a sign check of the pan-order measure on recorded motion."""
import numpy as np
__file__='score.py'; exec(open('score.py').read().split('path={i')[0])
D=[dec(q) for q in range(3)]
for q in range(3):
    r=[]
    for s in range(73,N,3):
        for i in range(s,s+3):
            for j in range(s,i):
                a=an[i,tgt[i]]-an[i,tgt[j]]
                if abs(a)>=5:
                    p=[S[min(b[k]+F[q](k)+49,b[k+1]-1),0] for k in (i,j)]; r.append((p[0]<p[1])==(a>0))
    print('recorded sets, pan order right',CN[q],round(np.mean(r),2),'n',len(r))
for ck in ('004000','008000','012000','016000'):
    P=np.load(f'res_{ck}.npz')['P']
    for q in range(3):
        own=[];oth=[];stay=[];diff=[];prs=[]
        for i in range(50,N):
            if not np.isfinite(P[q,i,0,0,0,0]): continue
            E=P[q,i][:,:,49,:5]; W=D[q][0][i]
            h=np.linalg.norm((np.concatenate([E,np.ones(E.shape[:-1]+(1,))],-1)@W)[:,:,None]-T[i],axis=-1).argmin(-1)
            t=tgt[i]; own.append((h[t]==t).mean()); o=[c for c in range(3) if c!=t]
            oth.append(np.mean([(h[c]==c).mean() for c in o])); stay.append(np.mean([(h[c]==t).mean() for c in o]))
            v=[]
            for c1 in range(3):
                for c2 in range(c1):
                    if abs(an[i,c1]-an[i,c2])>=5: v.append((E[c1,:,0].mean()<E[c2,:,0].mean())==(an[i,c1]>an[i,c2])); 
            if v: prs.append(np.mean(v))
        R=np.random.default_rng(0); prs=np.array(prs); ci=np.percentile([prs[R.integers(0,len(prs),len(prs))].mean() for _ in range(2000)],[2.5,97.5])
        print(ck,CN[q],f'text=recorded colour: hit {np.mean(own):.2f} | other text: hit named {np.mean(oth):.2f}, goes to recorded ball {np.mean(stay):.2f} | pan order seed-mean, per episode {prs.mean():.2f} [{ci[0]:.2f},{ci[1]:.2f}]')
