import sys,av,cv2; from common import *
cam=sys.argv[1]; EV={i:events(i) for i in range(N)}; want={}
for i in NEW:
    for q,k in enumerate(np.linspace(0,L[i]-1,24).round().astype(int)): want.setdefault(b[i]+k,[]).append((i,'o',q,k/30))
    for nm in ('grasp','release'):
        t=EV[i][nm]
        if t==t:
            for q,o in enumerate((-1.2,-.4,.2,.8,1.6,2.6)):
                k=int(np.clip((t+o)*30,0,L[i]-1)); want.setdefault(b[i]+k,[]).append((i,nm[0],q,k/30))
H={'p':((160,60,120),(179,255,255)),'l':((95,120,90),(112,255,255)),'g':((45,60,80),(80,255,255))}
def cen(im):
    h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); o=[]
    for lo,hi in H.values():
        m=cv2.inRange(h,lo,hi); m[:,400:]=0; n,_,st,ce=cv2.connectedComponentsWithStats(m); j=1+st[1:,4].argmax() if n>1 else 0
        o+= [round(ce[j][0],1),round(ce[j][1],1)] if n>1 and st[j,4]>150 else [np.nan]*2
    return o
def match(g,ref,y0,y1,x0,x1,p):
    a=g[max(0,y0-p):y1+p,max(0,x0-p):x1+p]; q=cv2.matchTemplate(a,ref[y0:y1,x0:x1],cv2.TM_CCOEFF_NORMED); _,mx,_,l=cv2.minMaxLoc(q); return l[0]-(x0-max(0,x0-p)),l[1]-(y0-max(0,y0-p)),round(mx,3)
files=sorted(glob.glob(f'{r}/videos/observation.images.{cam}/**/*.mp4',recursive=True)); tiles={}; rows=[]; prev=None; first={}
def frames(f):
    with av.open(f) as v:
        v.streams.video[0].thread_type='AUTO'
        for x in v.decode(video=0): yield float(x.time),x.to_ndarray(format='bgr24')
gr=lambda im:cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(3,3),0)
if cam=='front': ref=gr(next(frames(files[0]))[1])
n=int(b[N0])
for f in newfiles(cam):
    for t,im in frames(f):
        i=int(np.searchsorted(b,n,side='right')-1); k=n-b[i]; g=gr(im); s=cv2.resize(g,(160,120),interpolation=cv2.INTER_AREA).astype(np.int16); df=np.abs(s-prev) if prev is not None else s*0+99; prev=s
        row=[n,i,k,t,df.mean(),df.max(),cv2.Laplacian(g,cv2.CV_64F).var(),g.mean()]
        if cam=='front': row+=cen(im)+list(match(g,ref,285,335,425,595,40))+(list(match(g,ref,440,478,60,560,12))+list(match(g,ref,240,470,2,70,12)) if k%30==0 else [np.nan]*6)
        rows.append(row)
        if k==0: cv2.imwrite(f'first_{cam}_ep{i}.jpg',im)
        for w in want.get(n,[]): tiles[f'{w[0]}_{w[1]}_{w[2]}_{w[3]:.1f}']=cv2.resize(im,(320,240),interpolation=cv2.INTER_AREA)
        n+=1
c=['i','ep','k','t','diff','maxdiff','sharp','bright']+(['px','py','lx','ly','gx','gy','bx','by','bs','ex','ey','es','cx','cy','cs'] if cam=='front' else [])
D=pd.DataFrame(rows,columns=c); D.to_csv(f'{cam}_frames.csv',index=False); np.savez(f'tiles_{cam}.npz',**tiles)
print(cam,'new frames decoded',len(D),'table',b[-1]-b[N0],'pts increasing',bool((D.t.diff().dropna()>0).all()),'max pts step ms',round(D.t.diff().max()*1000,1))
