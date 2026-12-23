import cv2; from common import *
F=pd.read_csv('front_frames.csv'); W=pd.read_csv('wrist_frames.csv'); OP=np.loadtxt('../check_pink_batch2/positions.csv',delimiter=',')
J=['pan','lift','elbow','wflex','wroll','grip']; mv=np.r_[0,np.abs(np.diff(S[:,:5],axis=0)).max(1)*30]>5
pos={}
for i in range(N):
    if i<N0: pos[i]=list(OP[i]); continue
    q=F[F.ep==i]; s=q.iloc[:15].median(numeric_only=True); z=q.iloc[-15:].median(numeric_only=True); pos[i]=[s[c] for c in ('px','py','lx','ly','gx','gy')]; E=events(i)
    a,sb=A[b[i]:b[i+1]],S[b[i]:b[i+1]]; dv=np.abs(a-sb)[:,1]; ix=np.arange(b[i],b[i+1])-b[N0]; x=W['diff'].to_numpy()[ix]; y=F['diff'].to_numpy()[ix]
    rep=lambda D:(lambda x:float(((x<.25*np.minimum(np.r_[9e9,x[:-1]],np.r_[x[1:],9e9]))&mv[b[i]:b[i+1]]).sum()/mv[b[i]:b[i+1]].sum()))(D)
    fz=lambda D:max([0]+[len(k) for k in ''.join('1' if v<=1 else '0' for v in D['maxdiff'].to_numpy()[ix][1:]).split('0')])
    ok=q[q.bs>.9]; m=ok.set_index('k')[['bx','by']]; roll=m.rolling(15).median(); mvbox=[(round(k/30,1),int(u),int(v)) for k,u,v in zip(roll.index,roll.bx.diff(15),roll.by.diff(15)) if abs(u)+abs(v)>=3]
    order=''.join(c for _,c in sorted(zip((s.px,s.lx,s.gx),'粉蓝绿')))
    print(f"ep{i} {L[i]/30:.1f}s grasp {E['grasp']:.1f} rel {E['release']:.1f} idle {np.argmax(np.abs(sb-sb[0]).max(1)>2)/30:.1f}/{(len(sb)-1-np.where(np.abs(sb-sb[-1]).max(1)>2)[0][-1])/30:.1f} | open>10 {np.round(E['op'],1).tolist()} close<12 {np.round(E['cl'],1).tolist()} | {order} P({s.px:.0f},{s.py:.0f}) B({s.lx:.0f},{s.ly:.0f}) G({s.gx:.0f},{s.gy:.0f}) moved B({z.lx-s.lx:.0f},{z.ly-s.ly:.0f}) G({z.gx-s.gx:.0f},{z.gy-s.gy:.0f}) | box start({s.bx:.0f},{s.by:.0f}) end({z.bx:.0f},{z.by:.0f}) s{s.bs:.2f} jumps {mvbox[:1]}{mvbox[-1:]} | static edge {s.ex:.0f},{s.ey:.0f}({s.es:.2f}) {s.cx:.0f},{s.cy:.0f}({s.cs:.2f}) | lift max {dv.max():.1f} >15: {[round(k/30,2) for k in np.where(dv>15)[0]][:1]} n={int((dv>15).sum())} | wroll {np.median(sb[:,4]):.0f} [{sb[:,4].min():.0f},{sb[:,4].max():.0f}] | moving-repeat {rep(W['diff'].to_numpy()[ix]):.2f}/{rep(F['diff'].to_numpy()[ix]):.2f} frozen run {fz(W)}/{fz(F)} | sharpW {W.sharp.to_numpy()[ix].mean():.0f} bright {W.bright.to_numpy()[ix].mean():.0f}/{F.bright.to_numpy()[ix].mean():.0f}")
np.set_printoptions(precision=1,suppress=True,linewidth=150); st=np.array([S[b[i]] for i in range(N)]); en=np.array([S[b[i+1]-15:b[i+1]].mean(0) for i in range(N)])
print(J); 
for nm,x in (('START',st),('END',en)):
    print(nm,'\n',x[N0:]); [print(nm,k,'spread',np.ptp(x[a:c],0),'std',x[a:c].std(0),'mean',x[a:c].mean(0)) for k,a,c in (('trial2',0,6),('batch1',6,21),('batch2',21,36),('batch3',36,N),('all',0,N))]

p=np.array([pos[i] for i in range(N)]); np.savetxt('positions.csv',p,fmt='%.0f',delimiter=',',header='px,py,bx,by,gx,gy'); P=p[:,:2]
print('order left->right',[(i,''.join(c for _,c in sorted(zip(p[i,[0,2,4]],'PBG')))) for i in range(N)]); print('pink rank L/M/R',[(p[i,[0,2,4]]<p[i,0]).sum() for i in range(N)])
D=np.linalg.norm(P[:,None]-P[None],axis=2); print('consecutive dist',[(i,i+1,round(D[i,i+1])) for i in range(N-1)]); print('pairs <20px',[(i,j,round(D[i,j])) for i in range(N) for j in range(i+1,N) if D[i,j]<20])
im=cv2.imread('first_front_ep36.jpg'); im=(im*.45).astype(np.uint8)
for c in (170,237): cv2.line(im,(c,130),(c,345),(120,120,120),1)
cv2.line(im,(60,237),(330,237),(120,120,120),1)
for i,(x,y) in enumerate(P.astype(int)): cv2.circle(im,(x,y),6,(180,105,255) if i>=N0 else (0,220,255),-1); cv2.putText(im,str(i+1),(x+7,y+4),0,.45,(255,255,255),1)
cv2.putText(im,'pink start positions, episode no. 1-based; yellow = first 36, pink = new 14',(8,472),0,.45,(255,255,255),1); cv2.imwrite('pink_scatter.png',cv2.resize(im,None,fx=2,fy=2))
print('grid cols<170,<237 rows<237:',np.histogram2d(P[:,1],P[:,0],bins=[[0,237,480],[0,170,237,640]])[0].astype(int).tolist(),'x',P[:,0].min(),P[:,0].max(),'y',P[:,1].min(),P[:,1].max())
Z={c:np.load(f'tiles_{c}.npz') for c in ('front','wrist')}
def g(c,i,k):
    o=[]
    for n in sorted((n for n in Z[c].files if n.startswith(f'{i}_{k}_')),key=lambda n:int(n.split('_')[2])): o.append(cv2.putText(Z[c][n].copy(),f"{ {'o':'','g':'GRASP ','r':'REL '}[k]}{n.split('_')[3]}s",(5,20),0,.6,(0,255,255),2))
    while len(o)<(24 if k=='o' else 6): o.append(np.zeros((240,320,3),np.uint8))
    return o
for i in NEW:
    t=g('front',i,'o')+g('front',i,'g')+g('wrist',i,'g')+g('front',i,'r')+g('wrist',i,'r'); cv2.putText(t[0],f'ep{i} (no.{i+1})',(5,230),0,.7,(0,255,0),2)
    cv2.imwrite(f'sheet_ep{i:02d}.jpg',np.vstack([np.hstack(t[k:k+6]) for k in range(0,48,6)]),[1,85])
    w=g('wrist',i,'o'); cv2.imwrite(f'sheet_wrist_ep{i:02d}.jpg',np.vstack([np.hstack(w[k:k+6]) for k in range(0,24,6)]),[1,85])

print('grid 4x4 (x edges 80,135,190,240,300; y edges 165,210,250,290,335)\n',np.histogram2d(P[:,1],P[:,0],bins=[[0,210,250,290,480],[0,135,190,240,640]])[0].astype(int))
r_=[(p[i,[0,2,4]]<p[i,0]).sum() for i in range(N)]; print('L/M/R counts all',np.bincount(r_),'new',np.bincount(r_[N0:],minlength=3))
for i in range(N):
    f=('../check_pink5_trial2/' if i<6 else '../check_pink_batch1/' if i<21 else '../check_pink_batch2/' if i<36 else '')+f'first_front_ep{i}.jpg'; c=cv2.imread(f); h=cv2.cvtColor(c[270:440,0:14],cv2.COLOR_BGR2HSV); m=(h[...,0]>40)&(h[...,0]<90)&(h[...,1]>60)&(h[...,2]>50); print('mat text',i,round(270+np.where(m)[0].mean()) if m.any() else None,end='; ')
g=lambda f:cv2.GaussianBlur(cv2.createCLAHE(3,(8,8)).apply(cv2.cvtColor(cv2.imread(f),cv2.COLOR_BGR2GRAY)),(5,5),0)
ref=g('../check_pink_batch2/first_front_ep35.jpg'); r0=g('first_front_ep36.jpg'); print()
for n_,(y0,y1,x0,x1) in {'pillar':(30,130,0,60),'mat top-right':(55,150,500,610),'mat bottom':(425,475,150,500),'box':(280,340,410,610)}.items():
    o=[]
    for i in NEW:
        k=g(f'first_front_ep{i}.jpg'); q=[]
        for R in (ref,r0):
            z=cv2.matchTemplate(k[max(0,y0-35):y1+35,max(0,x0-35):x1+35],R[y0:y1,x0:x1],cv2.TM_CCOEFF_NORMED); _,m,_,l=cv2.minMaxLoc(z); q.append((l[0]-min(x0,35),l[1]-min(y0,35),round(m,2)))
        o.append((i,*q))
    print(n_,'(vs last of batch2, vs first of batch3)',o)
cv2.imwrite('strip.jpg',np.vstack([np.hstack([cv2.convertScaleAbs(cv2.imread(f),alpha=1.6) for f in ('../check_pink_batch2/first_front_ep35.jpg','first_front_ep36.jpg',f'first_front_ep{N-1}.jpg')])]))
