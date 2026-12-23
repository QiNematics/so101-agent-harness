import av,cv2; from common import *
f=sorted(glob.glob(f'{r}/videos/observation.images.front/**/*.mp4',recursive=True))[4]
n=int(b[N0]); hit={}; bg=None; ends={}
with av.open(f) as v:
    v.streams.video[0].thread_type='AUTO'
    for x in v.decode(video=0):
        im=x.to_ndarray(format='bgr24'); i=int(np.searchsorted(b,n,side='right')-1); k=n-b[i]; p=im[0:75,430:640].astype(np.int16)
        if k==30: bg=p.copy()
        if k>=30 and S[n,0]>-15:
            c=int((np.abs(p-bg).max(2)>60).sum())
            if c>150: hit.setdefault(i,[]).append((round(k/30,1),c))
        if k in (0,L[i]-1): ends[(i,k>0)]=im
        n+=1
for i,h in hit.items(): print('ep',i,len(h),'frames',h[0][0],'-',h[-1][0],'max',max(c for _,c in h))
print('no hit in others')
t=[cv2.putText(cv2.resize(ends[k],(320,240)),f"{k[0]} {'end' if k[1] else 'start'}",(5,20),0,.6,(0,255,255),2) for k in sorted(ends)]
while len(t)%6: t.append(t[0]*0)
cv2.imwrite('start_end.jpg',np.vstack([np.hstack(t[k:k+6]) for k in range(0,len(t),6)]),[1,88])
