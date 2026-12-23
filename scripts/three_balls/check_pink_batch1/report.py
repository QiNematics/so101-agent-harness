import cv2; from common import *
F=pd.read_csv('front_frames.csv'); W=pd.read_csv('wrist_frames.csv'); old=pd.read_csv('../check_pink5_trial2/front_track.csv')
J=['pan','lift','elbow','wflex','wroll','grip']; mv=np.r_[0,np.abs(np.diff(S[:,:5],axis=0)).max(1)*30]>5
pos={}
for i in range(N):
    q=(old[old.ep==i] if i<6 else F[F.ep==i]); s=q.iloc[:15].median(numeric_only=True); z=q.iloc[-15:].median(numeric_only=True); pos[i]=[s[c] for c in ('px','py','lx','ly','gx','gy')]; E=events(i)
    if i<6: continue
    a,sb=A[b[i]:b[i+1]],S[b[i]:b[i+1]]; dv=np.abs(a-sb)[:,1]; ix=np.arange(b[i],b[i+1])-b[6]; x=W['diff'].to_numpy()[ix]; y=F['diff'].to_numpy()[ix]
    rep=lambda D:(lambda x:float(((x<.25*np.minimum(np.r_[9e9,x[:-1]],np.r_[x[1:],9e9]))&mv[b[i]:b[i+1]]).sum()/mv[b[i]:b[i+1]].sum()))(D)
    fz=lambda D:max([0]+[len(k) for k in ''.join('1' if v<=1 else '0' for v in D['maxdiff'].to_numpy()[ix][1:]).split('0')])
    ok=q[q.bs>.9]; m=ok.set_index('k')[['bx','by']]; roll=m.rolling(15).median(); mvbox=[(round(k/30,1),int(u),int(v)) for k,u,v in zip(roll.index,roll.bx.diff(15),roll.by.diff(15)) if abs(u)+abs(v)>=3]
    order=''.join(c for _,c in sorted(zip((s.px,s.lx,s.gx),'粉蓝绿')))
    print(f"ep{i} {L[i]/30:.1f}s grasp {E['grasp']:.1f} rel {E['release']:.1f} idle {E['idle0']:.1f}/{E['idle1']:.1f} | open>10 {np.round(E['op'],1).tolist()} close<12 {np.round(E['cl'],1).tolist()} | {order} P({s.px:.0f},{s.py:.0f}) B({s.lx:.0f},{s.ly:.0f}) G({s.gx:.0f},{s.gy:.0f}) moved B({z.lx-s.lx:.0f},{z.ly-s.ly:.0f}) G({z.gx-s.gx:.0f},{z.gy-s.gy:.0f}) | box start({s.bx:.0f},{s.by:.0f}) end({z.bx:.0f},{z.by:.0f}) s{s.bs:.2f} jumps {mvbox[:1]}{mvbox[-1:]} | static edge {s.ex:.0f},{s.ey:.0f}({s.es:.2f}) {s.cx:.0f},{s.cy:.0f}({s.cs:.2f}) | lift max {dv.max():.1f} >15: {[round(k/30,2) for k in np.where(dv>15)[0]][:1]} n={int((dv>15).sum())} | wroll {np.median(sb[:,4]):.0f} [{sb[:,4].min():.0f},{sb[:,4].max():.0f}] | moving-repeat {rep(W['diff'].to_numpy()[ix]):.2f}/{rep(F['diff'].to_numpy()[ix]):.2f} frozen run {fz(W)}/{fz(F)} | sharpW {W.sharp.to_numpy()[ix].mean():.0f} bright {W.bright.to_numpy()[ix].mean():.0f}/{F.bright.to_numpy()[ix].mean():.0f}")
np.set_printoptions(precision=1,suppress=True,linewidth=150); st=np.array([S[b[i]] for i in range(N)]); en=np.array([S[b[i+1]-15:b[i+1]].mean(0) for i in range(N)])
print(J); print('START per ep\n',st,'\nspread all',np.ptp(st,0),'old',np.ptp(st[:6],0),'new',np.ptp(st[6:],0)); print('END per ep\n',en,'\nspread all',np.ptp(en,0),'new',np.ptp(en[6:],0))
p=np.array([pos[i] for i in range(N)]); np.savetxt('positions.csv',p,fmt='%.0f',delimiter=',',header='px,py,bx,by,gx,gy'); P=p[:,:2]
print('order left->right',[(i,''.join(c for _,c in sorted(zip(p[i,[0,2,4]],'PBG')))) for i in range(N)]); print('pink rank L/M/R',[(p[i,[0,2,4]]<p[i,0]).sum() for i in range(N)])
D=np.linalg.norm(P[:,None]-P[None],axis=2); print('consecutive dist',[(i,i+1,round(D[i,i+1])) for i in range(N-1)]); print('pairs <20px',[(i,j,round(D[i,j])) for i in range(N) for j in range(i+1,N) if D[i,j]<20])
im=cv2.imread('first_front_ep6.jpg'); im=(im*.45).astype(np.uint8)
for c in (170,237): cv2.line(im,(c,130),(c,345),(120,120,120),1)
cv2.line(im,(60,237),(330,237),(120,120,120),1)
for i,(x,y) in enumerate(P.astype(int)): cv2.circle(im,(x,y),6,(180,105,255) if i>5 else (0,220,255),-1); cv2.putText(im,str(i+1),(x+7,y+4),0,.45,(255,255,255),1)
cv2.putText(im,'pink start positions, episode no. 1-based; yellow = first 6, pink = new 15',(8,472),0,.45,(255,255,255),1); cv2.imwrite('pink_scatter.png',cv2.resize(im,None,fx=2,fy=2))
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
