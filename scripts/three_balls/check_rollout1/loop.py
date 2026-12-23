from still import *
Z=[np.load(f'chunks_{f}.npz') for f in range(5)]; I=np.concatenate([z['idx'] for z in Z]); C=np.concatenate([z['c'] for z in Z]).astype(float); o=np.argsort(I); I,C=I[o],C[o]
ep=np.searchsorted(b,I,side='right')-1; t=(I-b[ep])/30; g=np.array([e['grasp'] for e in EV]); r=np.array([e['release'] for e in EV]); T=np.array(L)/30; i0=np.array([e['idle0'] for e in EV]); i1=np.array([e['idle1'] for e in EV]); rest=T-i1
lift=np.full(N,np.nan); away=np.full(N,np.nan); over=np.full(N,np.nan)
for i in range(N):
    s=S[b[i]:b[i+1]]; k=int(g[i]*30); m=np.abs(s[k:,:3]-s[k,:3]).max(1)>4; lift[i]=g[i]+np.argmax(m)/30
    k=int(r[i]*30); near=np.abs(s[:k+1,:3]-s[k,:3]).max(1)<4; j=k
    while j>0 and near[j]: j-=1
    over[i]=j/30; m=np.abs(s[k:,:3]-s[k,:3]).max(1)>4; away[i]=r[i]+np.argmax(m)/30
print('grasp->lift s',np.percentile(lift-g,[0,50,100]).round(1),'over box before release',np.percentile(r-over,[0,50,100]).round(1),'release->leaves (4 deg)',np.percentile(away-r,[0,50,90,100]).round(1))
ph=np.array(['?']*len(I),dtype=object)
for nm,lo,hi in (('0 start still',0*g,i0),('1 approach',i0,g),('2 closed, before lift',g,lift),('3 carry',lift,over),('4 over box, before release',over,r),('5 after release, still',r,away),('6 return',away,rest),('7 rest',rest,T)): ph[(t>=lo[ep])&(t<hi[ep])]=nm
mv=lambda n:np.abs(C[:,:n,:5]-C[:,:1,:5]).max((1,2))
def dem(n): return np.array([np.abs(A[k:min(k+n,b[e+1]),:5]-A[k,:5]).max() for k,e in zip(I,ep)])
m={n:mv(n) for n in (30,50,60,100)}; d={n:dem(n) for n in (30,50,60,100)}
np.set_printoptions(linewidth=200,suppress=True)
print('largest arm joint movement in deg: medians predicted/recorded; share stuck = predicted <2 deg in 30 while recorded moves >4 deg within 100')
for p in sorted(set(ph)-{'?'}):
    z=ph==p; print(f'{p:28} n {z.sum():5}',' '.join(f'{n}: {np.median(m[n][z]):.1f}/{np.median(d[n][z]):.1f}' for n in m),'| pred<2 in 30: %.0f%% rec<2 in 30: %.0f%% | pred<1 in 30: %.0f%%'%tuple(100*x for x in ((m[30][z]<2).mean(),(d[30][z]<2).mean(),(m[30][z]<1).mean())),'| stuck30 & demo moves %.0f%%, of those pred moves >4 within 100: %.0f%%'%(100*((m[30][z]<2)&(d[100][z]>4)).mean(),100*(m[100][z][(m[30][z]<2)&(d[100][z]>4)]>4).mean() if ((m[30][z]<2)&(d[100][z]>4)).any() else np.nan))
# closed loop: jump to the recorded frame whose command and pose fit the end of the executed part best
sc=np.array([1,1,1,1,1,.5]); Rk=np.array([S[b[i]:b[i+1]][-15:].mean(0) for i in range(N)]); 
def sim(n,start,mode,tmax=45,lag=4,rng=None,noise=0,window=None):
    k=start; e0=ep[k]; tm=0; tr=[]
    pool0=(t>=r[ep]-.3) if window is None else window
    while tm<tmax:
        c=C[k,n-1]; s=C[k,max(0,n-1-lag)]; tm+=n/30; tr.append(I[k])
        # expected state = command minus the usual command/state offset near this frame
        off=(A[I[k]]-S[I[k]]); q=np.r_[c,s-off]
        P=pool0&((ep==e0) if mode=='same' else (ep!=e0) if mode=='other' else True); J=np.where(P)[0]
        X=np.c_[A[I[J]],S[I[J]]]; dd=(np.abs(X-q)*np.r_[sc,sc]).max(1)
        if noise: dd=dd+rng.random(len(dd))*noise
        k=J[dd.argmin()]
        if t[k]>=rest[ep[k]]-.3 or np.abs(S[I[k],:4]-Rk[ep[k],:4]).max()<4: return tm,tr
    return np.inf,tr
rng=np.random.default_rng(0)
print('\nclosed loop from release+0.1 s, time left after a release at 24 s is 21 s')
for mode,noise in (('same',0),('any',0),('other',0),('any',1.0),('any',2.0)):
    for n in (30,50,60,100):
        res=np.array([sim(n,np.where((ep==i)&(t>=r[i]+.1))[0][0],mode,rng=rng,noise=noise)[0] for i in range(N)]); f=np.isfinite(res)
        print(f'{mode:6} noise {noise}  steps {n:3}: reaches rest in 45 s {100*f.mean():.0f}%, in 21 s {100*(res<=21).mean():.0f}%, median time',np.median(res[f]).round(1) if f.any() else None)
np.savez('phase.npz',I=I,ep=ep,t=t,ph=ph.astype(str))
