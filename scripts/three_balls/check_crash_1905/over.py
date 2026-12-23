import sys,os,io,contextlib; H=os.path.expanduser('~/three_balls/'); sys.path[:0]=[H]
import warnings; warnings.filterwarnings('ignore')
src=open(H+'check_round1_blue/geo.py').read().split("print('shift vs ep index 49")[0].split("f49=")[0]
os.environ['CUDA_VISIBLE_DEVICES']=''; sys.path[:0]=[H+'check_box_clearance',H+'check_rollout1']; os.chdir(H+'check_box_clearance')
from clear import *; import cv2; from still import runs; import layout_view as V
os.chdir(H+'check_crash_1905'); np.set_printoptions(precision=1,suppress=True,linewidth=190)
Y=V.Layout(); C=Y.box.camera
ff=lambda i:H+('check_pink5_trial2' if i<6 else 'check_pink_batch1' if i<21 else 'check_pink_batch2' if i<36 else 'check_pink_batch3' if i<50 else 'check_round1_blue' if i<60 else 'check_round1_green_pink' if i<73 else 'check_round2' if i<97 else 'check_crash_1905')+f'/first_front_ep{i}.jpg'
Q=np.vstack([np.loadtxt(H+f,delimiter=',') for f in ('check_pink_batch3/positions.csv','check_round1_blue/positions.csv','check_round1_green_pink/positions.csv','check_round2/positions.csv','check_crash_1905/positions.csv')]); assert len(Q)==N
tgt=np.array(['PBG'.index(t[0].split()[2][0].upper()) for t in rd('/meta/episodes/**/*.parquet').sort_values('episode_index')['tasks']]); lay=[];br=[];col=[]
for i in range(N):
    im=cv2.imread(ff(i)); m=Y.measure(im); lay.append((m['mat'][0],m['box'][0],m['camera'])); br.append(im.mean()); col.append([im[95:125,340:380].mean((0,1)),im[8:73,205:300].mean((0,1))])
fm=lambda o:'  none ' if o is None else f'{o[0]:+.1f},{o[1]:+.1f},{o[2]:+.0f}°'
AX=np.array([3.88,0]); T=np.array([[ray(Q[i,2*c:2*c+2],.015)*100 for c in range(3)] for i in range(N)]); re_=np.linalg.norm(T-AX,axis=2); an=np.degrees(np.arctan2(T[...,1],T[...,0]-3.88))
def quad(i):
    o=lay[i][1]; o=np.zeros(3) if o is None else o; s=Y.box; c=s.moved(o)/100; h=cv2.convexHull(c.astype(np.float32))[:,0]; r_=cv2.boxPoints(cv2.minAreaRect(h)); return r_
wall=np.array([-sd(T[i]/100,quad(i))[0]*100 for i in range(N)]); K=np.arange(N); tr=re_[K,tgt]; ta=an[K,tgt]; tw=wall[K,tgt]
tip=fk(S[gk])[0][:,:2]*100
def after(i):
    q=quad(i); k0=b[i]+int(EV[i]['release']*30); k=np.arange(k0,b[i+1]); s,f_,m,_=fk(S[k]); p=np.concatenate([f_,m],1); low=p[...,2].min(1)-RIM; o=np.where(sd(s[:,:2],q)[0]>0)[0]; o=o[-1] if len(o) else 0; R_=EV[i]['release']
    st_=max([0]+[min(y,R_+8)-max(x,R_) for x,y in runs(i,S) if y>R_ and x<R_+8]); return st_,np.argmax(np.abs(S[k,:3]-S[k0,:3]).max(1)>4)/30,low[0]*1e3,low[max(o-3,0):o+4].min()*1e3
AF=np.array([after(i) for i in range(N)])
if __name__=='__main__':
    print('no. task  reach  angle wall | nearest other | FK-camera | mat off (cm away from arm, cm right, deg) | box off | still leaves relH exitH | bright')
    for i in range(97,N): d=[np.linalg.norm(T[i,tgt[i]]-T[i,c]) for c in range(3) if c!=tgt[i]]; print(i+1,'PBG'[tgt[i]],f'{tr[i]:.1f} {ta[i]:.0f} {tw[i]:.1f} | {min(d):.1f} | {np.linalg.norm(tip[i]-T[i,tgt[i]]):.1f} | {fm(lay[i][0])} | {fm(lay[i][1])} |',AF[i].round(1),f'| {br[i]:.0f} cam {lay[i][2]}')
