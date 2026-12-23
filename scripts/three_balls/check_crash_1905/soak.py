import sys,os,time,datetime as D; sys.path.insert(0,os.path.expanduser('~/three_balls')); import compare_arms as c, numpy as np
_,bus=c.make_buses(); bus.connect(handshake=False); T=float(sys.argv[1]); fails=[]; P=[]; tP=[]; V={n:[] for n in c.JOINTS}; vf={n:[] for n in c.JOINTS}; lat=[]
now=lambda:D.datetime.now().strftime('%H:%M:%S.%f')[:-3]
try:
    t0=time.perf_counter(); n=0; sec=0; j=0
    print('start',now())
    while (t:=time.perf_counter()-t0)<T:
        a=time.perf_counter()
        try: r=bus.sync_read('Present_Position',num_retry=0); P.append([r[k] for k in c.JOINTS]); tP.append(t); ok=1
        except Exception as e: fails.append((n,now(),str(e)[-90:])); ok=0
        lat.append(time.perf_counter()-a)
        # each motor's voltage once a second, spread over the ticks
        if n%5==0:
            m=c.JOINTS[(n//5)%6]
            try: V[m].append((t,bus.read('Present_Voltage',m,normalize=False,num_retry=0)))
            except Exception as e: vf[m].append((now(),str(e)[-60:]))
        n+=1; time.sleep(max(0,n/30-(time.perf_counter()-t0)))
        if len(fails)>40 and all(f[0]>=n-40 for f in fails[-40:]): print('40 failures in a row, stopping'); break
finally: bus.disconnect(disable_torque=False)
print('end',now(),'ticks',n,'ok',len(P),'sync failures',len(fails)); run=[]; 
for f in fails:
    if run and f[0]==run[-1][-1][0]+1: run[-1].append(f)
    else: run.append([f])
print('runs of failures (length,start)',[(len(q),q[0][1]) for q in run]); print([f for f in fails[:12]])
import re; print('failure named motor',{m:sum(f'motor {m}:' in f[2] for f in fails) for m in range(1,7)})
P=np.array(P); print('read time ms median/p99/max',np.round(np.percentile(np.array(lat)*1e3,[50,99,100]),2))
med=np.median(P,0); print('median pose',med.round(1),'range',np.ptp(P,axis=0).round(2)); d=np.abs(P[1:-1]-P[:-2]); u=np.abs(P[1:-1]-P[2:]); s=(P[1:-1]-P[:-2])*(P[1:-1]-P[2:])>0; o=np.argwhere((np.minimum(d,u)>1)&s); print('single-sample position outliers >1',[(c.JOINTS[b],round(tP[a+1],2),P[a:a+3,b].round(1).tolist()) for a,b in o])
for m in c.JOINTS:
    v=np.array(V[m]); x=v[:,1]; single=[(round(v[i,0],1),int(x[i])) for i in range(1,len(x)-1) if x[i]<min(x[i-1],x[i+1])-1 or x[i]>max(x[i-1],x[i+1])+1]
    print(m,'volt n',len(x),'failed',vf[m],'min/med/max',x.min()/10,np.median(x)/10,x.max()/10,'single-sample outliers',single)
