import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls/check_round1_blue'))
from common import *; import cv2,av,json
R=os.path.expanduser('~/three_balls/reference/'); f=sorted(glob.glob(f'{r}/videos/observation.images.front/**/*.mp4',recursive=True))[5]; n0=int(b[59]-b[50]); fr=[]
with av.open(f) as v:
    v.streams.video[0].thread_type='AUTO'
    for n,x in enumerate(v.decode(video=0)):
        if n0<=n<n0+30: fr.append(x.to_ndarray(format='bgr24').astype(float))
fr=np.array(fr); print('frames',len(fr),'largest pixel std',fr.std(0).max().round(1),'state change',np.ptp(S[b[59]:b[59]+30],axis=0).max().round(2)); im=np.median(fr,0).round().astype(np.uint8); cv2.imwrite(R+'front_round1.png',im)
g=cv2.GaussianBlur(im,(5,5),0).astype(float); G=g.mean(2)
# mat top edge: strongest dark->light step per column
pts=[]
for x in range(185,545,8):
    d=np.array([G[y+2:y+7,x-3:x+4].mean()-G[y-6:y-1,x-3:x+4].mean() for y in range(70,125)]); pts.append((x,70+int(d.argmax()),round(d.max(),1)))
print('top edge',pts)
pr=[]
for y in range(112,215,6):
    d=np.array([G[y-3:y+4,x-7:x-1].mean()-G[y-3:y+4,x+2:x+8].mean() for x in range(560,632)]); pr.append((560+int(d.argmax()),y,round(d.max(),1)))
print('right edge',pr)
pl=[]
for y in range(165,320,8):
    d=np.array([G[y-3:y+4,max(0,x-7):x-1].mean()-G[y-3:y+4,x+2:x+8].mean() for x in range(3,75)]); pl.append((3+int(d.argmax()),y,round(d.max(),1)))
print('left edge',pl)
h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); m=((h[...,0]>=18)&(h[...,0]<=32)&(h[...,1]>95)&(h[...,2]>110)).astype(np.uint8); m[:,:375]=0; cv2.imwrite('yellow.png',m*255)
s=(G>62).astype(np.uint8); s[:,:372]=0; s[:140]=0; _,lab,st,_=cv2.connectedComponentsWithStats(s); j=1+st[1:,4].argmax(); s=cv2.morphologyEx((lab==j).astype(np.uint8),3,np.ones((9,9),np.uint8)); c=max(cv2.findContours(s,0,1)[0],key=cv2.contourArea); print('silhouette',cv2.boundingRect(c),cv2.approxPolyDP(c,5,True)[:,0].tolist())
v=np.clip(im.astype(float)*2.2,0,255).astype(np.uint8); v=cv2.resize(v,None,fx=2,fy=2,interpolation=2)
for x,y,_ in pts+pr+pl: cv2.circle(v,(2*x,2*y),3,(0,0,255),-1)
cv2.polylines(v,[c*2],True,(0,255,0),1); cv2.imwrite('ref_check.png',np.vstack([v[60:900]])); cv2.imwrite('box_zoom.png',cv2.resize(im[150:430,365:640],None,fx=4,fy=4,interpolation=2))
