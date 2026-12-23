"""Front camera and box geometry from grasp points (FK) and picture corners."""
import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls/check_pink_batch3'))
from common import *; from fk import *
import csv
np.set_printoptions(precision=1,suppress=True,linewidth=200)
P=np.array([[float(v) for v in l.split(',')[:2]] for f in ('pink_batch3',) if os.path.exists(p:=os.path.expanduser(f'~/three_balls/check_{f}/positions.csv')) for l in open(p) if l.strip() and l[0]!='#'])
def front():
    r={}
    for f in ('check_pink5_trial2/front_track.csv','check_pink_batch1/front_frames.csv','check_pink_batch2/front_frames.csv','check_pink_batch3/front_frames.csv'):
        for x in csv.DictReader(open(os.path.expanduser('~/three_balls/'+f))):
            r[int(x['i'])]=(float(x['bx']),float(x['by']),float(x.get('bs') or x.get('bscore')))
    return np.array([r.get(i,(np.nan,)*3) for i in range(len(S))])
EV=[events(i) for i in range(N)]
for i,e in enumerate(EV):
    if e['grasp']!=e['grasp']: e['grasp']=15.1
gk=np.array([b[i]+int(EV[i]['grasp']*30)+6 for i in range(N)])
def rot(w):
    a=np.linalg.norm(w)+1e-12; k=w/a; K=np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]]); return np.eye(3)+np.sin(a)*K+(1-np.cos(a))*K@K
def proj(c,X): Y=(X-c[4:7])@rot(c[1:4]).T; return np.stack([320+c[0]*Y[:,0]/Y[:,2],240+c[0]*Y[:,1]/Y[:,2]],1)
C2=np.array([[378,138.8],[555.8,142.7],[609,301],[398.7,323],[381,376.8],[551,362.8]])   # now: rim BL BR FR FL, bottom FL FR
def boxpts(q,zt):
    x,y,a,w,d,H=q; ux=np.array([np.cos(a),np.sin(a)]); uy=np.array([-ux[1],ux[0]]); o=np.array([x,y])
    c=[o-w/2*ux-d/2*uy,o+w/2*ux-d/2*uy,o+w/2*ux+d/2*uy,o-w/2*ux+d/2*uy]; return np.array([[*k,zt+H] for k in c]+[[*c[3],zt],[*c[2],zt]])
def lm(f,x,it=200):
    l=1e-3; r=f(x)
    for _ in range(it):
        J=np.column_stack([(f(x+h)-r)/np.abs(h).max() for h in np.diag(np.maximum(1e-6,1e-6*np.abs(x)))]); A=J.T@J
        while True:
            s=np.linalg.solve(A+l*np.diag(np.diag(A)+1e-12),-J.T@r); r2=f(x+s)
            if r2@r2<r@r: x,r,l=x+s,r2,max(l/5,1e-9); break
            l*=4
            if l>1e12: return x,r
    return x,r
