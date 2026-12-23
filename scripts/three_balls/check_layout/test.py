import sys,os,glob,time; sys.path.insert(0,os.path.expanduser('~/three_balls')); import layout_view as V, cv2, numpy as np
cv2.setNumThreads(2); Y=V.Layout(); np.set_printoptions(precision=2,suppress=True,linewidth=160); ref=Y.reference
fmt=lambda r,s:f"{'None' if r[0] is None else r[0].round(2)} {r[1]:.0%} {V.advice(r[0],s)[0]}"
print('== synthetic: whole picture warped by a known table motion (plane of each part)'); rng=np.random.default_rng(1)
for kind,sh in (('mat',Y.mat),('box',Y.box)):
    err=[];none=0
    for k in range(40):
        t=np.r_[rng.uniform(-4,4,2),rng.uniform(-6,6)]; a=sh.project(np.zeros(3)).astype(np.float32); c=sh.project(t).astype(np.float32); H=cv2.findHomography(a,c)[0]
        w=cv2.warpPerspective(ref,H,(640,480),borderMode=cv2.BORDER_REPLICATE); w=np.clip(w+rng.normal(0,3,w.shape),0,255).astype(np.uint8); r=sh.locate(V.make_maps(w))
        if r[0] is None: none+=1
        else: err.append(np.r_[np.linalg.norm(sh.moved(r[0])-sh.moved(t),axis=1).max(),np.abs(r[0]-t)])
    err=np.array(err); print(kind,'n',len(err),'not seen',none,'largest point error cm median/max',np.median(err[:,0]).round(2),err[:,0].max().round(2),'angle err max',err[:,3].max().round(2),'over 0.3 cm:',(err[:,0]>.3).sum())
print('== real first frames'); F=[(int(f.split('_ep')[-1][:-4]),f) for d in ('check_pink_batch2','check_pink_batch3','check_round1_blue') for f in glob.glob(os.path.expanduser(f'~/three_balls/{d}/first_front_ep*.jpg'))]
F+=[('now 17:24',os.path.expanduser('~/three_balls/check_rollout1/front_spots.png')),('now 17:18',os.path.expanduser('~/three_balls/check_rollout1/front_after.png'))]
for i,f in sorted(F,key=lambda x:str(x[0]).zfill(9)):
    im=cv2.imread(f); t=time.time(); m=Y.measure(im); print('no.',i+1 if isinstance(i,int) else i,'| mat',fmt(m['mat'],Y.mat),'| box',fmt(m['box'],Y.box),'| cam',m['camera'],f'{time.time()-t:.2f}s')
print('== independent check: centre of the rim rectangle on the table, difference to the reference, cm')
def centre(im):
    y=V.make_maps(im)['yellow'].copy(); y[:,:380]=0; m=cv2.morphologyEx((y>30).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8)); c=[cv2.contourArea(k) for k in cv2.findContours(m,0,1)[0]]; k=max(cv2.findContours(m,0,1)[0],key=cv2.contourArea)[:,0].astype(np.float32)
    top=k[k[:,1]<k[:,1].max()+1]; return k
def rimc(im,c0):
    y=V.make_maps(im)['yellow']; R=[]
    for a in np.radians(np.arange(0,360,4)):
        u=np.array([np.cos(a),np.sin(a)]); s=np.arange(55,160,.25); p=(c0+s[:,None]*u).astype(np.float32); v=cv2.remap(y,p[None,:,0],p[None,:,1],1)[0]; k=np.where(v>.85*v.max())[0]; g=max(np.split(k,np.where(np.diff(k)>8)[0]+1),key=lambda z:v[z].max()); R.append(c0+s[g].mean()*u)
    R=np.array(R); return np.array(cv2.minAreaRect(V.Shape(R,R,.0776,Y.box.camera,'box').table.astype(np.float32))[0])
r0=rimc(ref,np.array([500,262.]))
D=[]
for i,f in sorted((x for x in F if isinstance(x[0],int)),key=lambda x:x[0]):
    im=cv2.imread(f); o=Y.box.locate(V.make_maps(im))[0]; c=rimc(im,np.array([495,235.]) if i<50 else np.array([500,262.]))-r0; 
    if o is not None: D.append(np.r_[i,o[:2],c])
D=np.array(D); e=np.abs(D[:,1:3]-D[:,3:]); print('frames',len(D),'median abs difference',np.median(e,0),'max',e.max(0)); print('no.50',D[D[:,0]==49])
print('== occlusion and wrong scenes')
a=ref.copy(); a[150:430,370:640]=30; print('box removed',fmt(Y.box.locate(V.make_maps(a)),Y.box)); a=ref.copy(); cv2.circle(a,(400,330),70,(120,150,200),-1); print('hand on box corner',fmt(Y.box.locate(V.make_maps(a)),Y.box)); a=ref.copy(); cv2.circle(a,(450,90),60,(120,150,200),-1); print('hand on mat edge',fmt(Y.mat.locate(V.make_maps(a)),Y.mat)); a=np.full_like(ref,25); m=Y.measure(a); print('dark picture',fmt(m['mat'],Y.mat),fmt(m['box'],Y.box))
a=np.roll(ref,(8,12),(0,1)); print('camera shifted 12,8 px: flag',Y.camera_moved(a)); print('arm over the table (recorded frames), blue episode 60:')
