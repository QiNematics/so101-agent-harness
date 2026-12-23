import sys,os,io,contextlib; H=os.path.expanduser('~/three_balls/'); sys.path[:0]=[H]
import warnings; warnings.filterwarnings('ignore')
src=open(H+'check_round1_blue/geo.py').read().split("print('shift vs ep index 49")[0].split("f49=")[0]
os.environ['CUDA_VISIBLE_DEVICES']=''; sys.path[:0]=[H+'check_box_clearance',H+'check_rollout1']; os.chdir(H+'check_box_clearance')
from clear import *; import cv2; from still import runs; import layout_view as V
os.chdir(H+'check_round1_green_pink'); np.set_printoptions(precision=1,suppress=True,linewidth=190)
Y=V.Layout(); C=Y.box.camera
ff=lambda i:H+('check_pink5_trial2' if i<6 else 'check_pink_batch1' if i<21 else 'check_pink_batch2' if i<36 else 'check_pink_batch3' if i<50 else 'check_round1_blue' if i<60 else 'check_round1_green_pink')+f'/first_front_ep{i}.jpg'
Q=np.vstack([np.loadtxt(H+f,delimiter=',') for f in ('check_pink_batch3/positions.csv','check_round1_blue/positions.csv','check_round1_green_pink/positions.csv')]); assert len(Q)==N
tgt=np.array(['PBG'.index(t[0].split()[2][0].upper()) for t in rd('/meta/episodes/**/*.parquet').sort_values('episode_index')['tasks']]); lay=[];br=[];col=[]
for i in range(N):
    im=cv2.imread(ff(i)); m=Y.measure(im); lay.append((m['mat'][0],m['box'][0],m['camera'])); br.append(im.mean()); col.append([im[95:125,340:380].mean((0,1)),im[8:73,205:300].mean((0,1))])
fm=lambda o:'  none ' if o is None else f'{o[0]:+.1f},{o[1]:+.1f},{o[2]:+.0f}°'
AX=np.array([3.88,0]); T=np.array([[ray(Q[i,2*c:2*c+2],.015)*100 for c in range(3)] for i in range(N)]); re_=np.linalg.norm(T-AX,axis=2); an=np.degrees(np.arctan2(T[...,1],T[...,0]-3.88))
def quad(i):
    o=lay[i][1]; o=np.zeros(3) if o is None else o; s=Y.box; c=s.moved(o)/100; h=cv2.convexHull(c.astype(np.float32))[:,0]; r_=cv2.boxPoints(cv2.minAreaRect(h)); return r_
wall=np.array([-sd(T[i]/100,quad(i))[0]*100 for i in range(N)]); K=np.arange(N); tr=re_[K,tgt]; ta=an[K,tgt]; tw=wall[K,tgt]
tip=fk(S[gk])[0][:,:2]*100
def after(i):
    q=quad(i); k0=b[i]+int(EV[i]['release']*30); k=np.arange(k0,b[i+1]); s,f_,m,_=fk(S[k]); p=np.concatenate([f_,m],1); low=p[...,2].min(1)-RIM; o=np.where(sd(s[:,:2],q)[0]>0)[0]; o=o[-1] if len(o) else 0; R_=EV[i]['release']
    st_=max([0]+[min(y,R_+8)-max(x,R_) for x,y in runs(i,S) if y>R_ and x<R_+8]); return st_,np.argmax(np.abs(S[k,:3]-S[k0,:3]).max(1)>4)/30,low[0]*1e3,low[max(o-3,0):o+4].min()*1e3
AF=np.array([after(i) for i in range(N)])
if __name__=='__main__':
    print('no. task  reach  angle wall | nearest other | FK-camera | mat off (cm away from arm, cm right, deg) | box off | still leaves relH exitH | bright')
    for i in range(50,N): d=[np.linalg.norm(T[i,tgt[i]]-T[i,c]) for c in range(3) if c!=tgt[i]]; print(i+1,'PBG'[tgt[i]],f'{tr[i]:.1f} {ta[i]:.0f} {tw[i]:.1f} | {min(d):.1f} | {np.linalg.norm(tip[i]-T[i,tgt[i]]):.1f} | {fm(lay[i][0])} | {fm(lay[i][1])} |',AF[i].round(1),f'| {br[i]:.0f} cam {lay[i][2]}')
    G=[('pink 1-50',(K<50)),('blue',tgt==1),('green',tgt==2),('pink 71-73',(K>=70)),('pink all',tgt==0),('round 1',K>=50)]
    for n,z in G:
        x=tr[z]; print(f"{n:11} n {z.sum()} reach min/med/max {x.min():.1f} {np.median(x):.1f} {x.max():.1f} | <25:{(x<25).sum()} 25-29:{((x>=25)&(x<29)).sum()} 29-33:{((x>=29)&(x<33)).sum()} 33-36:{((x>=33)&(x<36)).sum()} 36-40:{((x>=36)&(x<=40)).sum()} >40:{(x>40).sum()} | wall<5: {(tw[z]<5).sum()} [{', '.join(str(k+1)+':'+str(round(tw[k],1)) for k in K[z&(tw<5)])}] | angle med {np.median(ta[z]):.0f} <8:{(ta[z]<8).sum()} 8-16:{((ta[z]>=8)&(ta[z]<16)).sum()} >=16:{(ta[z]>=16).sum()}")
        rk=lambda M:np.bincount([(M[i]<M[i,tgt[i]]).sum() for i in K[z]],minlength=3); print('            rank among the 3 balls: by reach near/mid/far',rk(re_),' by side other/mid/box side',rk(T[...,1])); 
        mm=np.array([l[0] for l,u in zip(lay,z) if u and l[0] is not None]); bb=np.array([l[1] for l,u in zip(lay,z) if u and l[1] is not None]); print('            mat off median',np.median(mm,0).round(2),'range',mm.min(0).round(1),mm.max(0).round(1),'| box median',np.median(bb,0).round(2),'range',bb.min(0).round(1),bb.max(0).round(1),'| bright first frame',np.min(np.array(br)[z]).round(0),np.max(np.array(br)[z]).round(0),'mat BGR',np.median(np.array(col)[z][:,0],0).round(0),'floor',np.median(np.array(col)[z][:,1],0).round(0)); print('            still/leaves/relH/exitH median',np.median(AF[z],0).round(1),'start pose median',np.median(S[b[:-1]][z],0))
    # leave-one-out classification of the colour from non-colour cues
    def loo(X,z,k=3):
        X=np.asarray(X,float)[z]; X=(X-X.mean(0))/(X.std(0)+1e-9); y=tgt[z]; ok=[]
        for i in range(len(X)): d=np.linalg.norm(X-X[i],axis=1); d[i]=9e9; w=np.zeros(3); 
        # balanced centroid classifier
        for i in range(len(X)):
            m=np.arange(len(X))!=i; D=[np.linalg.norm(X[i]-X[m&(y==c)].mean(0)) if (m&(y==c)).any() else 9e9 for c in range(3)]; ok.append(np.argmin(D)==y[i])
        ok=np.array(ok); return np.mean([ok[y==c].mean() for c in np.unique(y)])
    B_=np.array([l[1] if l[1] is not None else [np.nan]*3 for l in lay]); M_=np.array([l[0] if l[0] is not None else [np.nan]*3 for l in lay]); print('box/mat not measured in',np.where(np.isnan(B_[:,0]))[0]+1,np.where(np.isnan(M_[:,0]))[0]+1)
    B_=np.nan_to_num(B_,nan=np.nanmedian(B_)); M_=np.nan_to_num(M_,nan=np.nanmedian(M_))
    feats={'box place':B_[:,:2],'mat place':M_[:,:2],'brightness+floor colour':np.c_[br,np.array(col)[:,1]],'start pose':S[b[:-1]][:,:5],'set of 3 positions regardless of colour':np.array([np.r_[np.sort(re_[i]),np.sort(T[i,:,1])] for i in K])}
    rng=np.random.default_rng(0)
    for sc,z in (('all 73',K>=0),('round 1 (51-73)',K>=50)):
        for n,X in feats.items():
            a=loo(X,z); keep=tgt.copy(); p=[]
            for _ in range(200): idx=np.where(z)[0]; tgt[idx]=rng.permutation(keep[idx]); p.append(loo(X,z))
            tgt[:]=keep; print(f'{sc:16}{n:42} balanced accuracy {a:.2f} (chance 0.33, shuffled 95% {np.percentile(p,95):.2f})')
    # which ball is the target by position rule
    for n,z in G[1:4]+[('round 1',K>=50),('all',K>=0)]:
        print(n,'target is farthest %.0f%% nearest %.0f%% boxmost %.0f%%'%tuple(100*np.mean([f(i) for i in K[z]]) for f in (lambda i:re_[i].argmax()==tgt[i],lambda i:re_[i].argmin()==tgt[i],lambda i:T[i,:,1].argmax()==tgt[i])))
