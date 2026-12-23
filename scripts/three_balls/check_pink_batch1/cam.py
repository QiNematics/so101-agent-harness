"""Front camera movement (feature matching on background only) and wrist sharpness on unblurred frames, trial 2 vs new batch."""
import av,cv2; from common import *
def grab(cam,idx):
    e2=e.set_index('episode_index'); out={}
    for i in range(N):
        f=glob.glob(f"{r}/videos/observation.images.{cam}/chunk-000/file-{int(e2.loc[i,f'videos/observation.images.{cam}/file_index']):03d}.mp4")[0]; t0=e2.loc[i,f'videos/observation.images.{cam}/from_timestamp']
        with av.open(f) as v:
            s=v.streams.video[0]
            for t in idx:
                v.seek(int((t0+t)/s.time_base),stream=s)
                for x in v.decode(s):
                    if x.time>=t0+t-.01: out[i,t]=x.to_ndarray(format='bgr24'); break
    return out
F=grab('front',[1.0]); G={i:cv2.cvtColor(F[i,1.0],cv2.COLOR_BGR2GRAY) for i in range(N)}
m=np.full((480,640),255,np.uint8); m[90:360,60:640]=0; m[0:200,0:240]=0   # ignore arm, table top, balls, box
cl=cv2.createCLAHE(4,(8,8)); o=cv2.SIFT_create(3000,contrastThreshold=.01); K={i:o.detectAndCompute(cl.apply(G[i]),m) for i in G}
for i in range(N):
    q=[a for a,c in cv2.BFMatcher().knnMatch(K[0][1],K[i][1],k=2) if a.distance<.75*c.distance]; a=np.float32([K[0][0][x.queryIdx].pt for x in q]); c=np.float32([K[i][0][x.trainIdx].pt for x in q])
    M,inl=cv2.estimateAffinePartial2D(a,c,ransacReprojThreshold=2) if len(q)>5 else (None,None)
    cx=np.array([320,240,1]); s='none' if M is None else f'centre shift {np.round(M@cx-cx[:2],1)} rot {np.degrees(np.arctan2(M[1,0],M[0,0])):.2f} scale {np.hypot(M[0,0],M[1,0]):.4f} inliers {inl.sum()}/{len(q)}'
    print('front ep',i,s)
W=grab('wrist',[.5,E0:=9.0,12.0]); 
for i in range(N): print('wrist ep',i,'laplacian var',[round(cv2.Laplacian(cv2.cvtColor(W[i,t],cv2.COLOR_BGR2GRAY),cv2.CV_64F).var()) for t in(.5,9.0,12.0)])
def two(i,j): return cv2.merge([G[i],G[j],G[j]])
cv2.imwrite('front_overlay.jpg',np.vstack([np.hstack([F[5,1.0],F[20,1.0]]),np.hstack([two(0,5),two(5,20)])]))
