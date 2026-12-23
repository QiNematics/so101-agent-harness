"""What moved in the front view: patches on pillar/background vs. on the mat, first frame of each new episode vs episode index 6."""
import cv2,numpy as np
G={}
for i in range(6,21):
    g=cv2.createCLAHE(3,(8,8)).apply(cv2.cvtColor(cv2.imread(f'first_front_ep{i}.jpg'),cv2.COLOR_BGR2GRAY)); G[i]=cv2.GaussianBlur(g,(5,5),0)
R={'pillar':(30,130,0,60),'mat top-right corner':(55,150,500,610),'mat bottom':(425,475,150,500),'mat left edge':(150,300,12,70),'window top':(48,80,150,230),'mat text':(290,350,0,12)}
for n,(y0,y1,x0,x1) in R.items():
    o=[]
    for i in G:
        p=25; a=G[i][max(0,y0-p):y1+p,max(0,x0-p):x1+p]; q=cv2.matchTemplate(a,G[6][y0:y1,x0:x1],cv2.TM_CCOEFF_NORMED); _,m,_,l=cv2.minMaxLoc(q); o.append((l[0]-min(x0,p),l[1]-min(y0,p),round(m,2)))
    print(n,dict(zip(G,o)))
cv2.imwrite('drift_strip.jpg',np.vstack([np.hstack([cv2.putText(cv2.convertScaleAbs(cv2.imread(f'first_front_ep{i}.jpg')[0:480,0:640],alpha=2.2),str(i),(300,40),0,1,(0,255,255),2) for i in r]) for r in ((6,7,8),(9,14,20))]))
