import sys,os; os.environ['CUDA_VISIBLE_DEVICES']=''; H=os.path.expanduser('~/three_balls/'); os.chdir(H+'check_box_clearance'); sys.path[:0]=[H+'check_box_clearance',H+'check_rollout1']
import warnings; warnings.filterwarnings('ignore')
from clear import *; import cv2,av; from still import runs
os.chdir(H+'check_round1_blue'); np.set_printoptions(precision=1,suppress=True,linewidth=180)
g=lambda im:cv2.GaussianBlur(cv2.cvtColor(im,6),(3,3),0).astype(np.float32)
def shift(a,c,box,m):
    x,y,w,h=box; X,Y=max(0,x-m),max(0,y-m); r=cv2.matchTemplate(c[Y:min(480,y+h+m),X:min(640,x+w+m)],a[y:y+h,x:x+w],5); _,s,_,p=cv2.minMaxLoc(r); d=[]
    for k,(i,n) in enumerate(((p[0],r.shape[1]),(p[1],r.shape[0]))):
        if 0<i<n-1: l=r[p[1],i-1:i+2] if k==0 else r[i-1:i+2,p[0]]; q=l[0]-2*l[1]+l[2]; d.append(i+(.5*(l[0]-l[2])/q if q else 0))
        else: d.append(i+1000)
    return np.array([d[0]+X-x,d[1]+Y-y,s])
f49=g(cv2.imread('../check_pink_batch3/first_front_ep49.jpg')); F0={i:g(cv2.imread(f'first_front_ep{i}.jpg')) for i in range(50,60)}
sh={}
print('shift vs ep index 49, px (dx,dy,score): rim back-left corner | logo front | mat top edge+corner | camera (floor glare)')
for i,im in F0.items():
    a=[shift(f49,im,bx,55) for bx in ((380,128,120,40),(455,322,85,40),(505,78,95,48),(205,8,95,65))]; sh[i]=(a[0][:2]+a[1][:2])/2; print(i,*[x.round(2) for x in a])
f=sorted(glob.glob(f'{r}/videos/observation.images.front/**/*.mp4',recursive=True))[5]; tr={i:[] for i in F0}; n=int(b[50]); base={}
with av.open(f) as vv:
    vv.streams.video[0].thread_type='AUTO'
    for x in vv.decode(video=0):
        i=int(np.searchsorted(b,n,side='right')-1); k=n-b[i]
        if k%3==0:
            c=g(x.to_ndarray(format='bgr24')); base.setdefault(i,c); y0=int(330+sh[i][1]); tr[i].append((k/30,*shift(base[i],c,(420,y0,160,34),10)))
        n+=1
mvt={}
for i,t in tr.items():
    t=np.array(t); R_=EV[i]['release']; ok=t[:,3]>.97; a=t[ok&(t[:,0]<R_-3)]; e_=t[ok&(t[:,0]>t[-1,0]-2)]; s=t[ok]; dv=np.hypot(*(s[:,1:3]-np.median(a[:,1:3],0)).T); mvt[i]=(np.median(e_[:,1:3],0)-np.median(a[:,1:3],0)); print(i,'box end minus before release px',mvt[i].round(2),'largest seen',dv.max().round(1),'at s',s[dv.argmax(),0],'release',round(R_,1))
B0=np.vstack([st[:50,:2],np.array([st[49,:2]+sh[i] for i in range(50,60)])]); Z=.015
pos=np.loadtxt('positions.csv',delimiter=','); AX=np.array([3.88,0])
def pol(u): xy=ray(u,Z)*100; return xy,np.linalg.norm(xy-AX),np.degrees(np.arctan2(xy[1],xy[0]-3.88))
print('\nblue starts: reach cm, angle, ball centre to box wall cm, FK tip vs camera cm')
tip=fk(S[gk])[0]; pinkd=[]; tab=[]
for i in range(50):
    xy,re_,an=pol(P[i]); pinkd.append((re_,an,-sd((xy/100)[None],rim(B0[i]))[0][0]*100))
pinkd=np.array(pinkd)
for i in range(50,60):
    o=[pol(pos[i-50][k:k+2]) for k in (2,0,4)]; q=rim(B0[i]); d=[-sd((x[0]/100)[None],q)[0][0]*100 for x in o]; tab.append((o[0][1],o[0][2],d[0])); XYp=np.array([ray(p,Z) for p in P])*100; n5=(np.linalg.norm(XYp-o[0][0],axis=1)<5).sum()
    print(f'{i}: blue {o[0][1]:.1f} cm {o[0][2]:.0f} deg wall {d[0]:.1f} FKdiff {np.linalg.norm(tip[i,:2]*100-o[0][0]):.1f} pink starts within 5 cm {n5} | pink {o[1][1]:.1f} {o[1][2]:.0f} wall {d[1]:.1f} | green {o[2][1]:.1f} {o[2][2]:.0f} wall {d[2]:.1f} | blue rank by reach {1+sum(x[1]<o[0][1] for x in o)} by side {1+sum(x[0][1]<o[0][0][1] for x in o)} | nearest other ball {min(np.linalg.norm(o[0][0]-o[k][0]) for k in (1,2)):.1f}')
print('pink set: wall distance min/median',pinkd[:,2].min().round(1),np.median(pinkd[:,2]).round(1),'<5 cm:',(pinkd[:,2]<5).sum())
rows=[]
for i in range(N):
    q=rim(B0[i]); k0=b[i]+int(EV[i]['release']*30); k=np.arange(k0,b[i+1]); s,ff,m,_=fk(S[k]); pt=np.concatenate([ff,m],1); low=pt[...,2].min(1)-RIM; pd,_=sd(pt[...,:2],q); z=np.where(np.abs(pd)<.003,pt[...,2],np.inf).min(1)-RIM
    pan=np.abs(S[k,0]-S[k0,0]); t3=np.argmax(pan>3); up=np.argmax(low>0) if (low>0).any() else -1; ins=sd(s[:,:2],q)[0]; o=np.where(ins>0)[0][-1]
    lf=max([0]+[min(e_,EV[i]['release']+8)-max(s_,EV[i]['release']) for s_,e_ in runs(i,S) if e_>EV[i]['release'] and s_<EV[i]['release']+8]); aw=np.argmax(np.abs(S[k,:3]-S[k0,:3]).max(1)>4)/30
    rows.append((low[0]*1e3,z.min()*1e3,low[t3]*1e3,np.linalg.norm(s[up,:2]-s[0,:2])*1e3,low[max(o-3,0):o+4].min()*1e3,lf,aw,ins[0]*1e3,S[k,5].max(),low[:o+1].min()*1e3))
a=np.array(rows); h=['release height','lowest over wall after','height when pan turned 3 deg','sideways travel until above rim','height leaving box','still s','leaves s','gap to wall at release','max opening','lowest']
print('\nmm against the rim (negative = below)'); print('ep',h)
for i in range(50,60): print(i,a[i].round(1))
for nm,z in (('pink all',slice(0,50)),('pink 22-50',slice(21,50)),('blue',slice(50,60))): print(nm,'median',np.median(a[z],0).round(1),'min',a[z].min(0).round(1),'max',a[z].max(0).round(1))
