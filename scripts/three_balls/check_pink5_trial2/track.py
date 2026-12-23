"""Front view: ball centres and box/table shift for every frame (640x480 px); detail sheets round grasp/release; codec-repeat rate while arm moves."""
import av,os,glob,cv2,numpy as np,pandas as pd
r=os.environ['DATA_ROOT']; rd=lambda p:pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(r+p,recursive=True)))
e=rd('/meta/episodes/**/*.parquet').sort_values('episode_index'); d=rd('/data/**/*.parquet').sort_values('index'); L=e['length'].tolist(); b=np.cumsum([0]+L)
S=np.stack(d['observation.state']); mv=np.r_[0,np.abs(np.diff(S[:,:5],axis=0)).max(1)*30]>5
H={'pink':((160,60,120),(179,255,255)),'blue':((95,120,90),(112,255,255)),'green':((45,60,80),(80,255,255))}
G={}
for i in range(len(L)):
    g=S[b[i]:b[i+1],5]; dg=np.r_[0,np.diff(g)]
    o=np.where((g[1:]>10)&(g[:-1]<=10))[0]; c=np.where((g[1:]<12)&(g[:-1]>=12))[0]; G[i]=(o/30,c/30)
def cen(im,x1=400):
    h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); o={}
    for k,(lo,hi) in H.items():
        m=cv2.inRange(h,lo,hi); m[:, x1:]=0; m[:90]=0 if False else m[:90]
        n,_,st,ce=cv2.connectedComponentsWithStats(m); 
        if n>1:
            j=1+st[1:,4].argmax()
            if st[j,4]>150: o[k]=(ce[j][0],ce[j][1],st[j,4])
    return o
rows=[];ref=None;fr={};n=0;keep={}
want={}
for i in range(len(L)):
    for nm,ts in (('grasp',[t for t in G[i][1] if t<19][-1:]),('release',[t for t in G[i][0] if t>19][:1])):
        for t in ts:
            for q,k in enumerate(np.arange(-1.6,2.4,.4)): want.setdefault(b[i]+int((t+k)*30),[]).append((i,nm,q,t+k))
def box(im): return cv2.GaussianBlur(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),(3,3),0)
for vf in sorted(glob.glob(f'{r}/videos/observation.images.front/**/*.mp4',recursive=True)):
    with av.open(vf) as v:
        v.streams.video[0].thread_type='AUTO'
        for f in v.decode(video=0):
            im=f.to_ndarray(format='bgr24'); g=box(im)
            if ref is None: ref=g; T=ref[285:335,425:595]; U=ref[380:470,100:560]; N=ref[60:200,0:50]
            q=cv2.matchTemplate(g[245:375,385:635],T,cv2.TM_CCOEFF_NORMED); _,mx,_,p=cv2.minMaxLoc(q)
            o=cen(im); rows.append([n,p[0]-40,p[1]-40,round(mx,3)]+[round(float(o[k][z]),1) if k in o else np.nan for k in H for z in (0,1)])
            for w in want.get(n,[]): keep[w[:3]]=(w[3],cv2.resize(im,(400,300)))
            n+=1
t=pd.DataFrame(rows,columns=['i','bx','by','bscore','px','py','lx','ly','gx','gy']); t['ep']=np.searchsorted(b,t.i,side='right')-1; t.to_csv('front_track.csv',index=False)
for i in range(len(L)):
    q=t[t.ep==i]; s=q.iloc[:15].median(); z=q.iloc[-15:].median()
    print(f'ep{i} start pink({s.px:.0f},{s.py:.0f}) blue({s.lx:.0f},{s.ly:.0f}) green({s.gx:.0f},{s.gy:.0f}) | end blue({z.lx:.0f},{z.ly:.0f}) green({z.gx:.0f},{z.gy:.0f}) | box shift vs ep0 start ({s.bx:.0f},{s.by:.0f}) end ({z.bx:.0f},{z.by:.0f}) score {s.bscore:.2f}/{z.bscore:.2f} | grip open>10 {np.round(G[i][0],1).tolist()} close<12 {np.round(G[i][1],1).tolist()}')
    gd=q[q.bscore>.9]; ch=gd[(gd.bx.diff().abs()>1)|(gd.by.diff().abs()>1)]; print('   box jumps at s',[(round((int(a)-b[i])/30,1),int(x),int(y)) for a,x,y in zip(ch.i,ch.bx,ch.by)][:10])
    for nm in ('grasp','release'):
        ims=[keep.get((i,nm,j)) for j in range(10)]; ims=[cv2.putText(x[1],f'ep{i} {nm} {x[0]:.1f}s',(8,26),0,.8,(0,255,255),2) if x else np.zeros((300,400,3),np.uint8) for x in ims]
        cv2.imwrite(f'detail_{nm}_ep{i}.jpg',np.vstack([np.hstack(ims[:5]),np.hstack(ims[5:])]),[1,88])
for cam in ('wrist','front'):
    x=pd.read_csv(f'{cam}_frames.csv')['diff'].fillna(1).to_numpy(); nb=np.minimum(np.r_[np.inf,x[:-1]],np.r_[x[1:],np.inf]); rep=x<.25*nb
    print(cam,'repeat share while arm moves %.3f (=%.1f new pictures/s), while still %.3f'%(rep[mv].mean(),30*(1-rep[mv].mean()),rep[~mv].mean()))
    print('   max mean-diff in still arm periods per ep (hand check)',[round(float(x[b[i]+1:b[i+1]][~mv[b[i]+1:b[i+1]]].max()),2) for i in range(len(L))])
