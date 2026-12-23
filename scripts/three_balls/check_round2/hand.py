import av,cv2; from common import *; import sys; sys.path.insert(0,os.path.expanduser('~/three_balls')); import layout_view as V
Y=V.Layout(); n=int(b[73]); st={}; bx=[]; hand={}
for f in sorted(glob.glob(f'{r}/videos/observation.images.front/**/*.mp4',recursive=True))[8:]:
    with av.open(f) as v:
        v.streams.video[0].thread_type='AUTO'
        for x in v.decode(video=0):
            i=int(np.searchsorted(b,n,side='right')-1); k=n-b[i]; m=n; n+=1
            still=np.abs(S[m]-S[b[i]])[:5].max()<2 or np.abs(S[m]-S[b[i+1]-1])[:5].max()<2
            if still or (i==96 and k%5==0): im=x.to_ndarray(format='bgr24')
            if still:
                h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[:120,180:640]; q=cv2.inRange(h,(0,25,90),(22,190,255)); q=cv2.morphologyEx(q,cv2.MORPH_OPEN,np.ones((5,5))); c=int((q>0).sum())
                if c>300: hand.setdefault(i,[]).append((k,c))
            if i==96 and k%5==0:
                o=Y.measure(im)['box'][0]; bx.append((round(k/30,1),None if o is None else o[:2].round(2).tolist()))
for i,h in hand.items(): print('skin-like area ep',i,'frames',h[0][0],'-',h[-1][0],'n',len(h),'max',max(c for _,c in h))
print(bx)
