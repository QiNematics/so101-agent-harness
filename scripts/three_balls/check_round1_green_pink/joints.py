import os,glob,numpy as np,pandas as pd
r=os.environ['DATA_ROOT']; d=pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(r+'/data/**/*.parquet',recursive=True))).sort_values('index')
J=['pan','lift','elbow','wflex','wroll','grip']; np.set_printoptions(precision=1,suppress=True,linewidth=170)
E={i:(np.stack(g['action']),np.stack(g['observation.state'])) for i,g in d.groupby('episode_index')}
print('NaN',any(np.isnan(x).any() for p in E.values() for x in p))
from collections import defaultdict
print('== tracking all episodes: |action-state| median, p95, max; best lag; residual median/p95 at lag')
for j,n in enumerate(J):
    e0=np.concatenate([np.abs(a[:,j]-s[:,j]) for a,s in E.values()]); best=min(range(0,16),key=lambda l:np.mean(np.concatenate([np.abs(a[:len(a)-l,j]-s[l:,j]) for a,s in E.values()])))
    q=np.concatenate([a[:len(a)-best,j]-s[best:,j] for a,s in E.values()]); print(f'{n:6} med {np.median(e0):5.1f} p95 {np.percentile(e0,95):5.1f} max {e0.max():5.1f} lag {best} -> med {np.median(np.abs(q)):4.1f} p95 {np.percentile(np.abs(q),95):4.1f} bias {np.median(q):+.1f} | frames at |a-s|>=14.9: {(e0>=14.9).sum()}')
for i,(a,s) in E.items():
    v=np.abs(np.diff(s,axis=0))*30; va=np.abs(np.diff(a,axis=0))*30; sp=v[:,:5].max(1); mv=np.where(va[:,:5].max(1)>5)[0]
    single=[(J[j],round(k/30,2),round(float(s[k,j]),1)) for j in range(6) for k in range(1,len(s)-1) if min(abs(s[k,j]-s[k-1,j]),abs(s[k,j]-s[k+1,j]))>8 and (s[k,j]-s[k-1,j])*(s[k,j]-s[k+1,j])>0]
    print(f'== ep{i} n={len(a)}'); print('  first state',s[0],'first action',a[0]); print('  jump (state range in first 1 s)',np.ptp(s[:30],axis=0)); print('  last .5s state',s[-15:].mean(0),' action',a[-15:].mean(0)); print('  speed last .5s deg/s',v[-15:].mean(0))
    print('  end minus start',s[-15:].mean(0)-s[0]); print('  idle start s',round(mv[0]/30,1) if len(mv) else None,'idle end s',round((len(a)-1-mv[-1])/30,1) if len(mv) else None,' single-sample outliers',single)
    print('  wroll state min/med/max',s[:,4].min(),np.median(s[:,4]),s[:,4].max(),' action',a[:,4].min(),np.median(a[:,4]),a[:,4].max())
    for nm,x in (('state',s),('action',a)):
        o=x[:,5]>15; ch=np.where(np.diff(o.astype(int)))[0]; print('  grip',nm,'>15% toggles',[(round((k+1)/30,1),'open' if o[k+1] else 'close') for k in ch],'max',x[:,5].max().round(1))
    print('  grip state each 1 s',s[::30,5].round(0).astype(int).tolist()); print('  grip act   each 1 s',a[::30,5].round(0).astype(int).tolist()); print('  pan state  each 1 s',s[::30,0].round(0).astype(int).tolist())
