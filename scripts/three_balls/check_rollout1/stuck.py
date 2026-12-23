import io,contextlib
with contextlib.redirect_stdout(io.StringIO()): from loop import *
pos=lambda x:int(np.searchsorted(I,x))
for lag in (2,4,8):
    for n in (30,50,60,100):
        w=[];ok=0
        for i in range(N):
            tm,tr=sim(n,np.where((ep==i)&(t>=r[i]+.1))[0][0],'any',lag=lag); ok+=np.isfinite(tm)
            if not np.isfinite(tm): w.append(ph[pos(tr[-1])])
        print('lag',lag,'steps',n,'ok',ok,'/50; stuck in phase',{x:w.count(x) for x in set(w)})
