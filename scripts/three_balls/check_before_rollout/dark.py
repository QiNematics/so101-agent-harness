from offline import *
from compare import fr,new
import cv2,contextlib
EP=[0,5,12,20,21,30,40,49]; out={'as recorded':[], 'darkened to now':[]}; gap={k:[] for k in out}
sc={c:new[c].mean()/np.mean([fr(i,5,c).mean() for i in EP]) for c in ('front','wrist')}; print('scale',sc)
for i in EP:
    e=events(i)
    for t in list(np.linspace(e['idle0'],e['grasp'],6))+[e['release']-.6]:
        k=int(t*30); o=obs(b[i]+k); n=min(100,L[i]-k); a=A[b[i]+k:b[i]+k+n]
        d=dict(o)
        for c in sc: d[f'observation.images.{c}']=(o[f'observation.images.{c}']*sc[c]).round().astype(np.uint8)
        for nm,x in zip(out,(o,d)):
            p=pred(x); out[nm].append(np.abs(p[:n]-a)); gap[nm].append(np.abs(p[0]-S[b[i]+k]))
for nm in out:
    e=np.concatenate(out[nm]); print(nm,'MAE',e.mean(0),'p95',np.percentile(e,95,axis=0),'first gap max',np.array(gap[nm]).max(0))
def edge(im):
    g=cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(3,3),0); return cv2.convertScaleAbs(cv2.magnitude(cv2.Sobel(g,5,1,0),cv2.Sobel(g,5,0,1)))
N=edge(new['front'])
for nm,(x,y,w,h) in {'box':(375,130,225,250),'mat right':(560,80,75,110)}.items():
    T=cv2.normalize(N[y:y+h,x:x+w],None,0,255,cv2.NORM_MINMAX); r=[]
    for i in range(0,50,3):
        q=edge(fr(i,5,'front')); m=30; X0,Y0=max(0,x-m),max(0,y-m); s=q[Y0:y+h+m,X0:min(640,x+w+m)]
        _,v,_,p=cv2.minMaxLoc(cv2.matchTemplate(s,T,cv2.TM_CCOEFF_NORMED)); r.append((i,x-(p[0]+X0),y-(p[1]+Y0),round(v,2)))
    print(nm,'now minus ep (dx,dy,score)',r)
for nm,im in (('now',new['front']),('ep49',fr(49,5,'front')),('ep21',fr(21,5,'front'))):
    h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); o=[]
    for c,(l,u) in {'pink':(160,179),'green':(45,85),'blue':(95,115)}.items():
        m=((h[...,0]>=l)&(h[...,0]<=u)&(h[...,1]>70)&(h[...,2]>60)).astype(np.uint8); m[:,:60]*=(c!='blue'); m[:,370:]=0
        n_,_,s,ce=cv2.connectedComponentsWithStats(m); j=1+s[1:,4].argmax(); px=im[_==j].mean(0); o.append((c,ce[j].round().tolist(),int(s[j,4]),'RGB',px[::-1].round().tolist()))
    print(nm,o)
