import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls/check_box_clearance')); sys.path.insert(1,os.path.expanduser('~/three_balls/check_before_rollout'))
from cover import *; os.environ.pop('CUDA_VISIBLE_DEVICES',None)
x,y=XY[:,0],XY[:,1]
def reg(n,m): print(f'{n:62} {int(m.sum()):3d}  episodes(from 1) {[int(i)+1 for i in np.where(m)[0]]}')
print('box side y>=9, middle 5..9, other side <5: counts',(y>=9).sum(),((y>=5)&(y<9)).sum(),(y<5).sum())
for t in (33,34,35,36,37,38): print('reach >',t,int((reach>t).sum()),end='; ')
print(); reg('view from the arm: middle far (5<=y<9, reach>34)',(y>=5)&(y<9)&(reach>34)); reg('view from the arm: middle far, reach>36',(y>=5)&(y<9)&(reach>36)); reg('view from the arm: left near (box side y>=9, reach<28)',(y>=9)&(reach<28)); reg('... reach<26',(y>=9)&(reach<26))
px,py=P[:,0],P[:,1]; reg('picture: middle column, top (py<200)',(px>150)&(px<235)&(py<200)); reg('picture: middle, bottom (py>=295)',(px>150)&(px<235)&(py>=295)); reg('picture: left column, bottom (py>=295)',(px<150)&(py>=295)); reg('picture: left column, py>=340',(px<150)&(py>=340)); reg('picture: left column, 200..295',(px<150)&(py>=200)&(py<295))
print('extremes: farthest',[(int(i)+1,round(reach[i],1),P[i].astype(int).tolist()) for i in np.argsort(-reach)[:8]],'nearest',[(int(i)+1,round(reach[i],1),P[i].astype(int).tolist()) for i in np.argsort(reach)[:8]])
D=np.linalg.norm(XY[:,None]-XY[None],axis=2); n5=(D<5).sum(1)-1; n3=(D<3).sum(1)-1
tilt=np.degrees(np.arccos(np.clip(R[:,2,2],-1,1))); g=np.array([e['grasp'] for e in EV]); idle=np.array([e['idle0'] for e in EV]); app=g-idle
tr=np.array([np.abs(A[k-30:k]-S[k-30:k]).mean(0) for k in gk]); lim=[110,100,96.8,95]
# last part of the approach: time from 8 cm distance to grasp, retries (gripper closings)
last=[]
for i in range(N):
    k=np.arange(b[i],gk[i]); t=tipR(S[k])[0]; d=np.linalg.norm(t-T[i],axis=1); w=np.where(d>.08)[0]; last.append((gk[i]-6-k[w[-1]])/30 if len(w) else np.nan)
last=np.array(last); ncl=np.array([len(e['grasp'] and [c for c in e['cl'] if c<=e['release']]) for e in EV])
rk=lambda a:np.argsort(np.argsort(a)).astype(float); sp=lambda a,c:np.corrcoef(rk(a),rk(c))[0,1]
o=np.argsort(reach); Q=[o[:17],o[17:33],o[33:]]
print('\nthirds by reach: near %.1f-%.1f, middle -%.1f, far -%.1f cm'%(reach[o[0]],reach[o[16]],reach[o[32]],reach[o[49]]))
for nm,a in (('tilt deg',tilt),('shoulder_lift',S[gk,1]),('elbow_flex',S[gk,2]),('wrist_flex',S[gk,3]),('approach s',app),('last 8 cm s',last),('|a-s| lift last 1 s',tr[:,1]),('|a-s| elbow last 1 s',tr[:,2]),('closings before release',ncl)): print(f'{nm:24} median near/mid/far',[round(float(np.median(a[z])),1) for z in Q],'max |.|',round(float(np.abs(a).max()),1),'spearman with reach %.2f'%sp(a,reach))
import offline as O, torch
J=O.J; err={w:np.zeros((N,6)) for w in ('approach','grasp')}; tip={w:np.zeros(N) for w in err}
for i in range(N):
    for w,ts in (('approach',np.linspace(max(idle[i],0),g[i]-1,6)),('grasp',g[i]+np.array([-.9,-.6,-.3,0,.3]))):
        e=[];d=[]
        for t in ts:
            k=int(np.clip(round(t*30),0,L[i]-1)); p=O.pred(O.obs(b[i]+k)); a=A[b[i]+k:b[i]+k+100]; p=p[:len(a)]; e.append(np.abs(p-a).mean(0)); d.append(np.linalg.norm(tipR(p)[0]-tipR(a)[0],axis=1).mean()*1e3)
        err[w][i]=np.mean(e,0); tip[w][i]=np.mean(d)
print('\nmodel vs recorded (training data), tip distance mm averaged over the 100-step chunk')
S3=[n5<=np.percentile(n5,33),n5>np.percentile(n5,67)]
for w in err:
    print(w,'near/mid/far',[round(float(np.median(tip[w][z])),1) for z in Q],'sparse(5cm neighbours<=%d, n=%d)/dense(n=%d)'%(np.percentile(n5,33),S3[0].sum(),S3[1].sum()),[round(float(np.median(tip[w][z])),1) for z in S3],'spearman reach %.2f neighbours %.2f'%(sp(tip[w],reach),sp(tip[w],n5)),'| lift,elbow deg near',err[w][Q[0]][:,1:3].mean(0).round(1),'far',err[w][Q[2]][:,1:3].mean(0).round(1))
# current picture
import cv2; im=cv2.imread('front_after.png'); print('\nbrightness now',round(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).mean(),1)); h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
for c,(l,u) in {'pink':(160,179),'green':(45,85),'blue':(95,115)}.items():
    m=((h[...,0]>=l)&(h[...,0]<=u)&(h[...,1]>70)&(h[...,2]>60)).astype(np.uint8); m[:120,:200]=0; _,_,s,ce=cv2.connectedComponentsWithStats(m); j=1+s[1:,4].argmax(); q_=ray(ce[j])*100; print(c,ce[j].round().astype(int),'area',s[j,4],'table reach %.1f angle %.0f'%(np.linalg.norm(q_-AX),np.degrees(np.arctan2(q_[1],q_[0]-3.88))))
old=cv2.imread(os.path.expanduser('~/three_balls/check_before_rollout/')+sorted(f for f in os.listdir(os.path.expanduser('~/three_balls/check_before_rollout')) if f.startswith('front_1'))[-1])
for nm,(X,Y,W_,H_) in {'box':(375,135,230,240),'mat right top':(540,80,90,90)}.items():
    t=cv2.cvtColor(old,6)[Y:Y+H_,X:X+W_]; s=cv2.cvtColor(im,6)[max(0,Y-30):Y+H_+30,X-30:min(640,X+W_+30)]; _,vv,_,pp=cv2.minMaxLoc(cv2.matchTemplate(s,t,5)); print(nm,'moved px since 17:01',pp[0]-30,pp[1]-min(30,Y),round(vv,2))
