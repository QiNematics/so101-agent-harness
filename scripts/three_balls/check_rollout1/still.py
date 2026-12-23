import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls/check_pink_batch3'))
from common import *
EV=[events(i) for i in range(N)]
def runs(i,X,thr=1.0,w=15):  # still spans: over the next 0.5 s no arm joint moves more than thr deg
    s=X[b[i]:b[i+1],:5]; n=len(s); m=np.array([np.ptp(s[k:k+w],axis=0).max()<thr for k in range(n-w)]); o=[];k=0
    while k<len(m):
        if m[k]:
            j=k
            while j<len(m) and m[j]: j+=1
            o.append((k/30,(j+w-1)/30)); k=j
        else: k+=1
    return o
if __name__=='__main__':
    g=np.array([e['grasp'] for e in EV]); r=np.array([e['release'] for e in EV]); T=np.array(L)/30; i1=np.array([e['idle1'] for e in EV]); i0=np.array([e['idle0'] for e in EV])
    q=lambda a:np.nanpercentile(a,[0,50,90,100]).round(1)
    print('[min,median,p90,max] s: first motion',q(i0),'grasp',q(g),'release',q(r),'rest reached',q(T-i1),'release->rest',q(T-i1-r),'still tail',q(i1),'length',q(T))
    for nm,X in (('follower state',S),('leader action',A)):
        for w,t,lo,hi in (('after grasp',g,-.5,4),('before release',r,-4,0),('after release',r,0,8)):
            d=[]
            for i in range(N):
                R=[min(e,t[i]+hi)-max(s,t[i]+lo) for s,e in runs(i,X) if e>t[i]+lo and s<t[i]+hi]; d.append(max(R) if R else 0)
            d=np.array(d); print(f'{nm:15}{w:15} longest still span [0,50,90,100]%',q(d),'episodes >=1 s:',(d>=1).sum(),'>=2 s:',(d>=2).sum(),'>=3.3 s:',(d>=3.3).sum())
    ip=np.array([np.argmax(np.abs(S[b[i]+int(r[i]*30):b[i+1],0]-S[b[i]+int(r[i]*30),0])>8)/30 for i in range(N)]); print('release -> pan has turned 8 deg away from the box, s',q(ip))
