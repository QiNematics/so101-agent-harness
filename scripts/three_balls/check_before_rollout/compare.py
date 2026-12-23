import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls/check_pink_batch3'))
import glob,cv2,numpy as np
from common import S,b,L
from lerobot.datasets import LeRobotDataset
ds=LeRobotDataset(os.environ['DATASET'],root=os.environ['DATA_ROOT'])
def fr(i,k,c): return (ds[int(b[i]+k)][f'observation.images.{c}'].permute(1,2,0)*255).round().byte().numpy()[...,::-1].copy()
def st(im):
    h=cv2.cvtColor(im,cv2.COLOR_BGR2HSV); m=im.reshape(-1,3).mean(0)
    return f'gray {cv2.cvtColor(im,cv2.COLOR_BGR2GRAY).mean():6.1f} RGB {m[2]:.0f}/{m[1]:.0f}/{m[0]:.0f} R/B {m[2]/m[0]:.2f} sat {h[...,1].mean():.0f} sharp {cv2.Laplacian(cv2.cvtColor(im,cv2.COLOR_BGR2GRAY),cv2.CV_64F).var():.0f}'
new={c:cv2.imread(sorted(glob.glob(f'{c}_1*.png'))[-1]) for c in ('front','wrist')}
reg={'mat top-right':(330,90,150,90),'mat bottom':(150,400,300,75),'box':(430,170,190,160),'table left':(0,300,60,120)}
for c in ('front','wrist'):
    print(c,'now     ',st(new[c]))
    for i in (0,10,20,21,28,35,36,42,49): print(c,f'ep{i:<6}',st(fr(i,5,c)))
ref=fr(49,5,'front')
def shift(a,c,box,m=25):
    x,y,w,h=box; t=cv2.cvtColor(a[y:y+h,x:x+w],cv2.COLOR_BGR2GRAY); X0,Y0=max(0,x-m),max(0,y-m); s=cv2.cvtColor(c[Y0:y+h+m,X0:x+w+m],cv2.COLOR_BGR2GRAY)
    _,v,_,p=cv2.minMaxLoc(cv2.matchTemplate(s,t,cv2.TM_CCOEFF_NORMED)); return p[0]+X0-x,p[1]+Y0-y,round(v,2)
for i in (36,42,48): print('ep',i,'vs ep49',{k:shift(ref,fr(i,5,'front'),v) for k,v in reg.items()})
print('now vs ep49',{k:shift(ref,new['front'],v) for k,v in reg.items()})
g=[new['front'],ref,new['wrist'],fr(49,5,'wrist')]
for im,t in zip(g,('front now','front ep49','wrist now','wrist ep49')): cv2.putText(im,t,(8,24),0,.8,(0,0,255),2)
cv2.imwrite('compare.jpg',np.vstack([np.hstack(g[:2]),np.hstack(g[2:])]),[1,92])
