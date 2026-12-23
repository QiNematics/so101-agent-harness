import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls/check_box_clearance')); os.environ['CUDA_VISIBLE_DEVICES']=''
from cam import *
v=np.load(os.path.expanduser('~/three_balls/check_box_clearance/cam.npy')); Z=.015
def ray(u,z=Z,c=v): d=np.array([(u[0]-320)/c[0],(u[1]-240)/c[0],1])@rot(c[1:4]); return (c[4:7]+d*(z-c[6])/d[2])[:2]
XY=np.array([ray(p) for p in P])*100; T,f,m,R=fk(S[gk]); G=T[:,:2]*100; AX=np.array([3.88,0])
reach=np.linalg.norm(XY-AX,axis=1); ang=np.degrees(np.arctan2(XY[:,1],XY[:,0]-3.88)); rg=np.linalg.norm(G-AX,axis=1)
import fk as F
F1=F.OFF
def tipR(s):   # light FK: tip and rotation only
    q=np.radians(s[:,:5]+F.OFF); n=len(s); R=np.tile(np.eye(3),(n,1,1)); p=np.zeros((n,3)); o=np.zeros(n); i=o+1
    for j,(t,u) in enumerate(F.B): c,z=np.cos(q[:,j]),np.sin(q[:,j]); p=p+R@np.array(t); R=R@F.q2R(u)@np.stack([c,-z,o,z,c,o,o,o,i],-1).reshape(n,3,3)
    return p+R@F.SITE,R
q=lambda a:np.percentile(a,[0,10,25,50,75,90,100]).round(1)
if __name__=='__main__':
    print('camera vs FK at grasp, cm: median %.1f p90 %.1f max %.1f'%tuple(np.percentile(np.linalg.norm(XY-G,axis=1),[50,90,100])))
    print('reach from pan axis cm [0,10,25,50,75,90,100]%: camera',q(reach),'FK',q(rg)); print('angle deg (+ = towards box)',q(ang)); print('x from base origin',q(XY[:,0]),'y',q(XY[:,1]))
    D=np.linalg.norm(XY[:,None]-XY[None],axis=2); print('neighbours within 3 cm',np.sort((D<3).sum(1)-1),'within 5',np.sort((D<5).sum(1)-1))
    re=[0,24,28,32,36,40,50]; ae=[-40,0,8,16,24,60]
    re=[0,20,24,28,32,36,45]; print('reach rows',re,'angle cols',ae); H=np.histogram2d(reach,ang,[re,ae])[0].astype(int); print(H,H.sum())
    ye=np.arange(-6,19,4); xe=np.arange(18,46,4); print('x rows (away from arm) cm',xe,' y cols (+ = box side)',ye); print(np.histogram2d(XY[:,0],XY[:,1],[xe,ye])[0].astype(int))
    print('neighbour counts 3cm / 5cm at grid nodes: rows x, cols y'); 
    for x in range(20,45,3): print(x,[(int((np.linalg.norm(XY-[x,y],axis=1)<3).sum()),int((np.linalg.norm(XY-[x,y],axis=1)<5).sum())) for y in range(-6,19,3)],[tuple(proj(v,np.array([[x/100,y/100,Z]]))[0].round().astype(int).tolist()) for y in (-6,3,15)])
    xb=[60,150,235,326]; yb=[110,200,295,387]; print('picture thirds rows y',yb,'cols x',xb); print(np.histogram2d(P[:,1],P[:,0],[yb,xb])[0].astype(int))
    for r in ((105,155),(105,340),(192,155),(192,340),(280,155),(280,340)): xy=ray(r)*100; print('picture',r,'-> x %.1f y %.1f reach %.1f angle %.0f'%(*xy,np.linalg.norm(xy-AX),np.degrees(np.arctan2(xy[1],xy[0]-3.88))))
    # reach with vertical / tilted gripper at grasp height
    lift=np.arange(-100,101,2.); el=np.arange(-97,98,2.); L_,E_=np.meshgrid(lift,el); 
    for tilt in (0,15,30,45,60):
        best=[]
        for w in np.arange(-95,96,2.):
            s=np.zeros((L_.size,6)); s[:,1]=L_.ravel()-F1[1]; s[:,2]=E_.ravel()-F1[2]; s[:,3]=w; s[:,4]=-90
            t,R0=tipR(s); a=np.degrees(np.arccos(np.clip(R0[:,2,2],-1,1))); k=(np.abs(t[:,2]-.017)<.004)&(np.abs(a-tilt)<2)&(t[:,0]>0)
            if k.any(): best+=list(np.linalg.norm(t[k][:,:2]-[.0388,0],axis=1)*100)
        print('gripper tilt from vertical',tilt,'reach cm min/max',(round(min(best),1),round(max(best),1)) if best else None)
    tilt=np.degrees(np.arccos(np.clip(R[:,2,2],-1,1))); print('recorded tilt at grasp',q(tilt))
