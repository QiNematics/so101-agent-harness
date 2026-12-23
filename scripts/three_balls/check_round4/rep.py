import cv2; from common import *
np.set_printoptions(precision=1,suppress=True,linewidth=170)
F=pd.read_csv('front_frames.csv'); W=pd.read_csv('wrist_frames.csv'); mv=np.r_[0,np.abs(np.diff(S[:,:5],axis=0)).max(1)*30]>5
print('tasks',{i:t for i,t in zip(e.episode_index[N0:],e.tasks[N0:])}); pos=[]
for i in NEW:
    q=F[F.ep==i]; s=q.iloc[:15].median(numeric_only=True); z=q.iloc[-15:].median(numeric_only=True); E=events(i); pos.append([s[c] for c in ('px','py','lx','ly','gx','gy')])
    a,sb=A[b[i]:b[i+1]],S[b[i]:b[i+1]]; dv=np.abs(a-sb)[:,1]; ix=np.arange(b[i],b[i+1])-b[N0]
    rep=lambda D:(lambda x:float(((x<.25*np.minimum(np.r_[9e9,x[:-1]],np.r_[x[1:],9e9]))&mv[b[i]:b[i+1]]).sum()/mv[b[i]:b[i+1]].sum()))(D)
    fz=lambda D:max([0]+[len(k) for k in ''.join('1' if v<=1 else '0' for v in D['maxdiff'].to_numpy()[ix][1:]).split('0')])
    ok=q[q.bs>.9]; m=ok.set_index('k')[['bx','by']]; roll=m.rolling(15).median(); J=[(round(k/30,1),int(u),int(v)) for k,u,v in zip(roll.index,roll.bx.diff(15),roll.by.diff(15)) if abs(u)+abs(v)>=3]
    order=''.join(c for _,c in sorted(zip((s.px,s.lx,s.gx),'PBG')))
    print(f"ep{i} {L[i]/30:.1f}s grasp {E['grasp']:.1f} rel {E['release']:.1f} idle {np.argmax(np.abs(sb-sb[0]).max(1)>2)/30:.1f}/{(len(sb)-1-np.where(np.abs(sb-sb[-1]).max(1)>2)[0][-1])/30:.1f} | open {np.round(E['op'],1).tolist()} close {np.round(E['cl'],1).tolist()} | {order} P({s.px:.0f},{s.py:.0f}) B({s.lx:.0f},{s.ly:.0f}) G({s.gx:.0f},{s.gy:.0f}) moved P({z.px-s.px:.0f},{z.py-s.py:.0f}) B({z.lx-s.lx:.0f},{z.ly-s.ly:.0f}) G({z.gx-s.gx:.0f},{z.gy-s.gy:.0f}) | box start({s.bx:.0f},{s.by:.0f}) end({z.bx:.0f},{z.by:.0f}) s{s.bs:.2f} jumps {J[:1]}{J[-1:]} | lift dev max {dv.max():.1f} n>15 {int((dv>15).sum())} | wroll {np.median(sb[:,4]):.0f} [{sb[:,4].min():.0f},{sb[:,4].max():.0f}] | repeat {rep(W['diff'].to_numpy()[ix]):.2f}/{rep(F['diff'].to_numpy()[ix]):.2f} frozen {fz(W)}/{fz(F)} | sharpW {W.sharp.to_numpy()[ix].mean():.0f} bright W/F {W.bright.to_numpy()[ix].mean():.0f}/{F.bright.to_numpy()[ix].mean():.0f}")
np.savetxt('positions.csv',np.array(pos),fmt='%.0f',delimiter=',',header='px,py,bx,by,gx,gy')
st=np.array([S[b[i]] for i in range(N)]); en=np.array([S[b[i+1]-15:b[i+1]].mean(0) for i in range(N)])
for nm,x in (('START',st),('END',en)):
    print(nm); print(x[N0:]); [print(nm,k,'min',x[a:c].min(0),'max',x[a:c].max(0),'median',np.median(x[a:c],0)) for k,a,c in (('pink 1-21',0,21),('pink 22-50',21,50),('round1',50,73),('round2',73,97),('round3',97,121),('round4',121,N))]
for p,k in (('../check_pink_batch3/',(36,50)),('./',(121,N))): 
    for c in ('front','wrist'): D=pd.read_csv(f'{p}{c}_frames.csv'); print(p,c,'brightness per episode',D.groupby('ep').bright.mean().round(1).tolist(),'sharp',D.groupby('ep').sharp.mean().round(0).tolist())
for nm,fl in (('pink ep 37-50',[f'../check_pink_batch3/first_front_ep{i}.jpg' for i in range(36,50)]),('round2',[f'first_front_ep{i}.jpg' for i in NEW])):
    im=[cv2.imread(f) for f in fl]; print(nm,'BGR of mat patch, box patch, arm',*[np.mean([x[y0:y1,x0:x1].reshape(-1,3).mean(0) for x in im],0).round(1) for y0,y1,x0,x1 in ((95,125,340,380),(320,355,420,580),(50,90,110,150))])
Z={c:np.load(f'tiles_{c}.npz') for c in ('front','wrist')}
def g(c,i,k):
    o=[]
    for n in sorted((n for n in Z[c].files if n.startswith(f'{i}_{k}_')),key=lambda n:int(n.split('_')[2])): o.append(cv2.putText(Z[c][n].copy(),f"{ {'o':'','g':'GRASP ','r':'REL '}[k]}{n.split('_')[3]}s",(5,20),0,.6,(0,255,255),2))
    while len(o)<(24 if k=='o' else 6): o.append(np.zeros((240,320,3),np.uint8))
    return o
for i in NEW:
    t=g('front',i,'o')+g('front',i,'g')+g('wrist',i,'g')+g('front',i,'r')+g('wrist',i,'r'); cv2.putText(t[0],f'ep{i} (no.{i+1})',(5,230),0,.7,(0,255,0),2)
    cv2.imwrite(f'sheet_ep{i:02d}.jpg',np.vstack([np.hstack(t[k:k+6]) for k in range(0,48,6)]),[1,85])
gg=lambda f:cv2.GaussianBlur(cv2.createCLAHE(3,(8,8)).apply(cv2.cvtColor(cv2.imread(f),6)),(5,5),0); R=gg('../check_pink_batch3/first_front_ep49.jpg')
for n_,(y0,y1,x0,x1) in {'floor glare (camera)':(8,73,205,300),'wall left low (camera)':(215,290,0,22),'mat top-right':(55,150,500,610),'mat bottom':(425,475,150,500),'box':(280,340,410,610)}.items():
    o=[]
    for i in NEW:
        k=gg(f'first_front_ep{i}.jpg'); z=cv2.matchTemplate(k[max(0,y0-35):y1+35,max(0,x0-35):x1+35],R[y0:y1,x0:x1],5); _,m,_,l=cv2.minMaxLoc(z); o.append((l[0]-min(x0,35),l[1]-min(y0,35),round(m,2)))
    print(n_,'shift vs ep 50 (dx,dy,score)',o)
