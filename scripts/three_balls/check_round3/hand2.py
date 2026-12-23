import av,cv2; from common import *
n=int(b[103]); buf={}; t85=[]
for f in sorted(glob.glob(f'{r}/videos/observation.images.front/**/*.mp4',recursive=True))[11:]:
    with av.open(f) as v:
        v.streams.video[0].thread_type='AUTO'
        for x in v.decode(video=0):
            i=int(np.searchsorted(b,n,side='right')-1); k=n-b[i]; m=n; n+=1
            for nm,ref in (('start',b[i]),('end',b[i+1]-1)):
                if np.abs(S[m]-S[ref])[:5].max()<1.5 and (k<150 if nm=='start' else k>L[i]-150): 
                    im=x.to_ndarray(format='bgr24'); buf.setdefault((i,nm),[]).append((k,cv2.resize(im[:,160:],(120,120),interpolation=3).astype(np.int16)))
                    if i==103 and k<16 and nm=='start': t85.append(cv2.putText(cv2.resize(im,(320,240)),str(k),(5,230),0,.8,(0,255,255),2))
for (i,nm),q in buf.items():
    med=np.median([z for _,z in q],0); a=[(k,int((np.abs(z-med).max(2)>25).sum())) for k,z in q]; bad=[k for k,c in a if c>60]
    if bad: print(i,nm,'moving/other object frames',bad[0],'-',bad[-1],'count',len(bad),'of',len(q),'max area',max(c for _,c in a))
cv2.imwrite('ep97_start.jpg',np.vstack([np.hstack(t85[k:k+4]) for k in range(0,16,4)]))
