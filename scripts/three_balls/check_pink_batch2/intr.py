import av,cv2; from common import *
f=sorted(glob.glob(f'{r}/videos/observation.images.front/**/*.mp4',recursive=True))[3]; f2=f.replace('images.front','images.wrist')
n=int(b[N0]); hit={}; big={}; W={}; bg=None
want={}
for i,ts in ((21,(42.5,43.5,44,44.3,44.6,44.8)),(32,(41.5,42.2,42.6,42.9,43.3,44)),(28,(41,42,43,44,44.5,44.8)),(23,(13.5,14.3,15,15.6,16.2,17))):
    for q,t in enumerate(ts): want[int(b[i]+min(L[i]-1,round(t*30)))]=(i,q,t)
T={}
for cam,g in (('f',f),('w',f2)):
    n=int(b[N0])
    with av.open(g) as v:
        v.streams.video[0].thread_type='AUTO'
        for x in v.decode(video=0):
            if cam=='f' or n in want:
                im=x.to_ndarray(format='bgr24')
                if cam=='f':
                    i=int(np.searchsorted(b,n,side='right')-1); k=n-b[i]
                    # background corner right of the box / top strip, only when arm is at the left (pan > -20) 
                    p=im[0:75,430:640].astype(np.int16)
                    if k==30: bg=p.copy()
                    if k>=30 and S[n,0]>-15: 
                        c=int((np.abs(p-bg).max(2)>60).sum()); 
                        if c>40: hit.setdefault(i,[]).append((k/30,c))
                if n in want: T[(cam,)+want[n]]=im
            n+=1
for i,h in hit.items(): t=[a for a,_ in h]; print('ep',i,'intrusion frames',len(h),'from %.1f to %.1f s'%(t[0],t[-1]),'max px',max(c for _,c in h))
rows=[]
for i in (21,32,28,23):
    for cam in 'fw':
        rows.append(np.hstack([cv2.putText(cv2.resize(T[k],(320,240)),f'{k[1]} {k[3]}s',(5,20),0,.6,(0,255,255),2) for k in sorted((k for k in T if k[0]==cam and k[1]==i),key=lambda k:k[2])]))
cv2.imwrite('special.jpg',np.vstack(rows),[1,88])
cv2.imwrite('intr_zoom.jpg',np.hstack([cv2.convertScaleAbs(cv2.resize(T[k][0:120,400:640],None,fx=3,fy=3),alpha=1.8) for k in (('f',21,5,44.8),('f',32,3,42.9))]))
np.set_printoptions(precision=1,suppress=True)
for i in (21,28): print(i,'first states',S[b[i]:b[i]+60:10].tolist() if i==21 else '','last 2 s',S[b[i+1]-60:b[i+1]:10].round(1).tolist())
s=S[b[28]:b[29],:]; print('ep28 last speed deg/s',(np.abs(np.diff(s[-10:],axis=0))*30).mean(0))
