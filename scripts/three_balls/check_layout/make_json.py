import cv2,json,os,numpy as np
R=os.path.expanduser('~/three_balls/reference/'); im=cv2.imread(R+'front_round1.png'); cam=np.load(os.path.expanduser('~/three_balls/check_box_clearance/cam.npy'))[:7]
G=cv2.GaussianBlur(im,(3,3),0).astype(np.float32); gr=G.mean(2); ye=np.clip(np.minimum(G[...,1],G[...,2])-G[...,0],0,90)
smp=lambda I,p:cv2.remap(I,p[...,0].astype(np.float32),p[...,1].astype(np.float32),1)
def refine(P,Nn,f,R_=6):
    t=np.arange(-R_,R_+.1,.25); L=P[:,None]+t[None,:,None]*Nn[:,None]; v=f(L,Nn[:,None]); return P+t[v.argmax(1)][:,None]*Nn,v.max(1)
step=lambda L,n:smp(gr,L+3*n)-smp(gr,L-3*n)
def path(pts,sp,inside):
    pts=np.array(pts,float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(pts,axis=0),axis=1))]; q=np.arange(0,s[-1],sp); p=np.column_stack([np.interp(q,s,pts[:,k]) for k in (0,1)]); d=np.gradient(p,axis=0); n=np.column_stack([-d[:,1],d[:,0]]); n/=np.linalg.norm(n,axis=1)[:,None]
    return p,n*np.where(((np.array(inside)-p)*n).sum(1)<0,-1,1)[:,None]
def smooth(p,w=5):
    q=np.pad(p,((w//2,w//2),(0,0)),'edge'); return np.column_stack([np.convolve(q[:,k],np.ones(w)/w,'valid') for k in (0,1)])
top,nt=path([(190,93),(230,91.5),(300,90),(400,90),(460,93),(520,98),(545,101),(557,106),(566,114),(575,130),(583,148),(590,166)],6,(330,300))
top,vt=refine(top,nt,step); top=smooth(top)
lef,nl=path([(50,165),(35,205),(21,245),(11,278),(3,305)],6,(330,300)); 
f2=lambda L,n:-(smp(gr,L+3*n)-smp(gr,L-3*n)); lef,vl=refine(lef,nl,f2); lef=smooth(lef)
print('mat strength top min',vt.min().round(1),'left min',vl.min().round(1))
# box rim: ridge of yellow around its centre
c=np.array([500,262.]); a=np.radians(np.arange(0,360,4)); rim=[]
for t in a:
    u=np.array([np.cos(t),np.sin(t)]); s=np.arange(60,160,.25); v=smp(ye,(c+s[:,None]*u)[None])[0]; k=np.where(v>.85*v.max())[0]; g=np.split(k,np.where(np.diff(k)>8)[0]+1); g=max(g,key=lambda z:v[z].max()); rim.append(c+s[g].mean()*u)
rim=np.array(rim); d=np.roll(rim,-1,0)-np.roll(rim,1,0); nr=np.column_stack([-d[:,1],d[:,0]]); nr/=np.linalg.norm(nr,axis=1)[:,None]
low=[[388,190],[380,270],[388,396],[395,408],[410,415],[545,400],[606,349]]
print('rim yellow',smp(ye,rim[None])[0].min().round(0),np.median(smp(ye,rim[None])).round(0))
def line(p,q): p,q=np.array(p,float),np.array(q,float); return np.cross([*p,1],[*q,1])
def cross(l,m): x=np.cross(l,m); return (x[:2]/x[2]).round(1).tolist()
fit=lambda p:(lambda vx,vy,x,y:line((x,y),(x+vx,y+vy)))(*cv2.fitLine(p.astype(np.float32),2,0,.01,.01).ravel())
E=[fit(rim[(rim[:,1]<185)&(rim[:,0]>420)&(rim[:,0]<540)]),fit(rim[(rim[:,0]>560)&(rim[:,1]>200)&(rim[:,1]<310)]),fit(rim[(rim[:,1]>345)&(rim[:,0]>440)&(rim[:,0]<580)]),fit(rim[(rim[:,0]<410)&(rim[:,1]>205)&(rim[:,1]<330)])]
corn=dict(back_left=cross(E[0],E[3]),back_right=cross(E[0],E[1]),front_right=cross(E[2],E[1]),front_left=cross(E[2],E[3]))
mt=fit(top[(top[:,0]>440)&(top[:,0]<530)]); mr=fit(top[top[:,1]>118])
J=dict(source='so101_three_balls episode index 59, first second, front camera, median of 30 frames',size=[640,480],camera=cam.tolist(),camera_note='f, rotation vector, position m; arm base frame, x away from the arm, y towards the box',
 mat=dict(points=np.vstack([top,lef]).round(2).tolist(),normals=np.vstack([nt,-nl]).round(4).tolist(),height_m=-.0024,corner_back_right=cross(mt,mr),note='only this corner is inside the picture'),
 box=dict(points=rim.round(2).tolist(),normals=nr.round(4).tolist(),height_m=.0776,rim_corners=corn,bottom_corners=dict(front_left=[395,412],front_right=[549,400])),
 outlines=[dict(part='mat',points=top.round(1).tolist()),dict(part='mat',points=lef.round(1).tolist()),dict(part='box',points=np.vstack([rim,rim[:1]]).round(1).tolist()),dict(part='box',points=low)])
json.dump(J,open(R+'layout_round1.json','w'),indent=1); print(corn,J['mat']['corner_back_right'])
