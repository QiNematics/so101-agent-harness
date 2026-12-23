from cover import *
import cv2
I={k:cv2.imread(f'bg_{k}.png') for k in ('now_1724','1718','1701','ep49_idx','ep21_idx')}
def pre(im): 
    g=cv2.createCLAHE(6,(8,8)).apply(cv2.GaussianBlur(cv2.cvtColor(im,6),(3,3),0)); return g
def sh(a,c,box,m=20):
    x,y,w,h=box; t=a[y:y+h,x:x+w]; X0,Y0=max(0,x-m),max(0,y-m); s=c[Y0:min(480,y+h+m),X0:min(640,x+w+m)]; r=cv2.matchTemplate(s,t,5); _,v_,_,p=cv2.minMaxLoc(r); return p[0]+X0-x,p[1]+Y0-y,round(v_,2)
G={k:pre(x) for k,x in I.items()}
reg={'floor glare':(205,8,95,65),'top right object':(590,0,50,28),'wall left low':(0,215,22,75),'mat top edge':(260,75,250,30),'mat corner':(520,85,90,80),'box rim':(385,135,225,60)}
for k in ('1718','1701','ep49_idx','ep21_idx'): print('now minus',k,{n:tuple(-x if i<2 else x for i,x in enumerate(sh(G['now_1724'],G[k],b_))) for n,b_ in reg.items()})
h=cv2.cvtColor(I['now_1724'],cv2.COLOR_BGR2HSV); pos={}
for c,(l,u) in {'pink':(165,179),'blue':(95,115),'green':(45,85)}.items():
    m=((h[...,0]>=l)&(h[...,0]<=u)&(h[...,1]>70)&(h[...,2]>60)).astype(np.uint8); m[:185,:190]*=0 if c!='green' else 1; m[:,385:]=0; _,_,s,ce=cv2.connectedComponentsWithStats(m); j=1+s[1:,4].argmax(); pos[c]=ce[j]; print(c,ce[j].round(1),'area',s[j,4])
D0=np.linalg.norm(XY[:,None]-XY[None],axis=2); 
def inhull(p):
    a=np.sort(np.arctan2(*(XY-p).T[::-1])); return np.max(np.diff(np.r_[a,a[0]+2*np.pi]))<np.pi
for lab,sft in (('no correction',(0,0)),('camera shift +9,+1 removed',(9,1))):
    for c in ('pink','blue'):
        xy=ray(pos[c]-np.array(sft))*100; d=np.linalg.norm(XY-xy,axis=1); j=int(d.argmin()); print(f'{lab:28}{c:5} reach {np.linalg.norm(xy-AX):.1f} angle {np.degrees(np.arctan2(xy[1],xy[0]-3.88)):.0f} side {xy[1]:.1f} within3 {(d<3).sum()} within5 {(d<5).sum()} nearest ep {j+1} {d[j]:.1f} cm at px {P[j].astype(int)}; next',[(int(i)+1,round(float(d[i]),1)) for i in np.argsort(d)[1:4]],'inside hull',inhull(xy))
