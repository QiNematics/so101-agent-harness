import sys,os,io,contextlib; H=os.path.expanduser('~/three_balls/'); sys.path[:0]=[H]
import warnings; warnings.filterwarnings('ignore')
src=open(H+'check_round1_blue/geo.py').read().split("print('shift vs ep index 49")[0].split("f49=")[0]
os.environ['CUDA_VISIBLE_DEVICES']=''; sys.path[:0]=[H+'check_box_clearance',H+'check_rollout1']; os.chdir(H+'check_box_clearance')
from clear import *; import cv2; from still import runs; import layout_view as V
os.chdir(H+'check_round4'); np.set_printoptions(precision=1,suppress=True,linewidth=190)
Y=V.Layout(); C=Y.box.camera
ff=lambda i:H+('check_pink5_trial2' if i<6 else 'check_pink_batch1' if i<21 else 'check_pink_batch2' if i<36 else 'check_pink_batch3' if i<50 else 'check_round1_blue' if i<60 else 'check_round1_green_pink' if i<73 else 'check_round2' if i<97 else 'check_crash_1905' if i<103 else 'check_round3' if i<121 else 'check_round4')+f'/first_front_ep{i}.jpg'
Q=np.vstack([np.loadtxt(H+f,delimiter=',') for f in ('check_pink_batch3/positions.csv','check_round1_blue/positions.csv','check_round1_green_pink/positions.csv','check_round2/positions.csv','check_crash_1905/positions.csv','check_round3/positions.csv','check_round4/positions.csv')]); assert len(Q)==N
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
    for i in range(121,N): d=[np.linalg.norm(T[i,tgt[i]]-T[i,c]) for c in range(3) if c!=tgt[i]]; print(i+1,'PBG'[tgt[i]],f'{tr[i]:.1f} {ta[i]:.0f} {tw[i]:.1f} | {min(d):.1f} | {np.linalg.norm(tip[i]-T[i,tgt[i]]):.1f} | {fm(lay[i][0])} | {fm(lay[i][1])} |',AF[i].round(1),f'| {br[i]:.0f} cam {lay[i][2]}')
    R2=K>=73; SET=np.where(R2,(K-73)//3,-1); ORD=np.where(R2,(K-73)%3,-1)
    R3=K>=121; G=[('round4 pink',R3&(tgt==0)),('round4 blue',R3&(tgt==1)),('round4 green',R3&(tgt==2)),('round4',R3),('all pink',tgt==0),('all blue',tgt==1),('all green',tgt==2)]
    B_=np.array([l[1] if l[1] is not None else [np.nan]*3 for l in lay]); M_=np.array([l[0] if l[0] is not None else [np.nan]*3 for l in lay]); print('box/mat not measured',np.where(np.isnan(B_[:,0]))[0],np.where(np.isnan(M_[:,0]))[0])
    print('SETS: order | ball shifts cm between consecutive episodes (P B G) | box shift | mat shift')
    for s_ in range(16,(N-73)//3):
        k=73+3*s_; print(s_+1,f'idx {k}-{k+2}',''.join('PBG'[t] for t in tgt[k:k+3]),*[np.linalg.norm(T[j+1]-T[j],axis=1).round(1) for j in (k,k+1)],'box',*[(B_[j+1]-B_[j])[:2].round(1) for j in (k,k+1)],'mat',*[(M_[j+1]-M_[j])[:2].round(1) for j in (k,k+1)])
    for n,z in G:
        x=tr[z]; rk=lambda M:np.bincount([(M[i]<M[i,tgt[i]]).sum() for i in K[z]],minlength=3)
        print(f"{n:11} n {z.sum()} reach {x.min():.1f} {np.median(x):.1f} {x.max():.1f} | <25:{(x<25).sum()} 25-29:{((x>=25)&(x<29)).sum()} 29-33:{((x>=29)&(x<33)).sum()} 33-36:{((x>=33)&(x<36)).sum()} 36-40:{((x>=36)&(x<=40)).sum()} >40:{(x>40).sum()} | wall<5 {[(int(k),round(tw[k],1)) for k in K[z&(tw<5)]]} 5-7:{((tw[z]>=5)&(tw[z]<7)).sum()} | angle <8:{(ta[z]<8).sum()} 8-16:{((ta[z]>=8)&(ta[z]<16)).sum()} >=16:{(ta[z]>=16).sum()} | near/mid/far {rk(re_)} away/mid/box side {rk(T[...,1])} order in set {np.bincount(ORD[z&R2],minlength=3)}")
        print('    box med',np.nanmedian(B_[z],0).round(2),'mat med',np.nanmedian(M_[z],0).round(2),'| still/leaves/relH/exitH med',np.median(AF[z],0).round(1),'min exit',AF[z,3].min().round(0))
    rng=np.random.default_rng(0); y0=tgt.copy(); br=np.array(br); col=np.array(col)
    B_=np.where(np.isnan(B_),np.nanmedian(B_,0),B_); M_=np.where(np.isnan(M_),np.nanmedian(M_,0),M_)
    feats={'box':B_[:,:2],'box+rot':B_,'mat':M_[:,:2],'start pose':S[b[:-1]][:,:5],'light':np.c_[br,col[:,1]],'three places, colour-blind':np.array([np.r_[np.sort(re_[i]),np.sort(T[i,:,1])] for i in K]),'order in set':np.eye(3)[ORD]}
    def score(X,y,grp,kind):
        X=(X-X.mean(0))/(X.std(0)+1e-9); D=np.linalg.norm(X[:,None]-X[None],axis=2); ok=[]
        for i in range(len(X)):
            m=grp!=grp[i]
            if kind=='centroid': v=[-np.linalg.norm(X[i]-X[m&(y==c)].mean(0)) for c in range(3)]
            else: j=np.where(m)[0][np.argsort(D[i,m],kind='stable')[:5]]; v=[(y[j]==c).sum()/max((y[m]==c).sum(),1) for c in range(3)]
            ok.append(np.argmax(v)==y[i])
        ok=np.array(ok); return np.mean([ok[y==c].mean() for c in range(3)])
    BM=np.c_[B_[:,:2],M_[:,:2]]; old=K[K<50]; bg=K[(K>=50)&(tgt!=0)]; newp=K[(K>=50)&(tgt==0)]; cd=lambda p,q:np.linalg.norm(BM[p][:,None]-BM[q][None],axis=2)
    nn=np.sort(cd(old,bg),1)[:,:3].mean(1); ko=old[np.argsort(nn)]
    en_=lambda P:2*cd(P,bg).mean()-cd(P,P).mean()-cd(bg,bg).mean()
    eo=[]
    for _ in range(30): eo.append(min((i for i in old if i not in eo),key=lambda i:en_(np.r_[newp,eo+[i]].astype(int))))
    print('nearness (cm, box+mat, mean of 3 nearest blue/green) of old pink',dict((int(i),round(float(v),2)) for i,v in zip(old,nn)))
    scen=[('round 4',R3),('rounds 2-4',R2),('all',K>=0),('no old pink',K>=50)]
    for q in (10,20,30):
        for nm,o in (('near',ko),('energy',np.array(eo))):
            sel=np.sort(o[:q]); scen.append((f'+{q} old {nm}',np.isin(K,sel)|(K>=50))); print('SELECT',q,nm,'keep',sel.tolist(),'exclude',[int(i) for i in old if i not in sel],'energy dist',round(float(en_(np.r_[newp,sel])),3),'colours',np.bincount(tgt[np.isin(K,sel)|(K>=50)]).tolist())
    print('energy dist no old',round(float(en_(newp)),3),'all old',round(float(en_(np.r_[newp,old])),3))
    for sc,z in scen:
        idx=K[z]; grp=np.where(R2[idx],1000+SET[idx],idx)
        for n,X in feats.items():
            if n=='order in set' and sc not in ('round 4','rounds 2-4'): continue
            for kind in ('centroid','5nn'):
                a=score(X[idx],y0[idx],grp,kind); p=[]
                for _ in range(200):
                    y=y0[idx].copy(); q=np.where(R2[idx])[0].reshape(-1,3)
                    for w in q: y[w]=rng.permutation(y[w])
                    o=np.where(~R2[idx])[0]; y[o]=rng.permutation(y[o]); p.append(score(X[idx],y,grp,kind))
                print(f'{sc:18}{n:28}{kind:9} {a:.2f} shuffled mean {np.mean(p):.2f} 95% {np.percentile(p,95):.2f}',' <-- above' if a>np.percentile(p,95) else '')
    for n,z in G+[('all',K>=0)]:
        print(n,'target farthest %.0f%% nearest %.0f%% boxmost %.0f%%'%tuple(100*np.mean([f(i) for i in K[z]]) for f in (lambda i:re_[i].argmax()==tgt[i],lambda i:re_[i].argmin()==tgt[i],lambda i:T[i,:,1].argmax()==tgt[i])))

    # box-place accuracy over 30 random draws of 20 old pink
    for n in ('box','mat','light'):
        a=[]
        for q in range(30):
            z=np.isin(K,np.random.default_rng(100+q).choice(50,20,replace=False))|(K>=50); idx=K[z]; a.append([score(feats[n][idx],y0[idx],np.where(R2[idx],1000+SET[idx],idx),k) for k in ('centroid','5nn')])
        print('30 draws of 20 old pink',n,'mean',np.mean(a,0).round(2),'range',np.min(a,0).round(2),np.max(a,0).round(2))
    near=(np.linalg.norm(B_[:,:2]-[-2.3,-.6],axis=1)<1); print('episodes with the box within 1 cm of old pink place: P/B/G',np.bincount(y0[near],minlength=3),'elsewhere',np.bincount(y0[~near],minlength=3))
    print('closeness to (-2.3,-0.6) per ep 121+',dict((int(k),round(float(np.linalg.norm(B_[k,:2]-[-2.3,-.6])),1)) for k in K[K>=121]))
