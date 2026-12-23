from cam import *; import fk as F
def surf(n,name,post):
    raw=open(F.D+'assets/'+name,'rb').read(); k=int.from_bytes(raw[80:84],'little')
    t=np.frombuffer(raw[84:],dtype=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]),count=k)['v'].astype(float); t=t/1000 if np.abs(t).max()>5 else t
    a=np.linalg.norm(np.cross(t[:,1]-t[:,0],t[:,2]-t[:,0]),axis=1); r=np.random.default_rng(0); j=r.choice(k,n,p=a/a.sum()); u=np.sort(r.random((n,2)),1)
    return post(t[j,0]*u[:,:1]+t[j,1]*(u[:,1:]-u[:,:1])+t[j,2]*(1-u[:,1:]))
F.FOLh=np.vstack([F.FOLh,surf(1200,'wrist_roll_follower_so101_v1.stl',lambda v:v@q2R([0,1,0,0]).T+[0,-.000218,.00095])]); F.MJh=np.vstack([F.MJh,surf(600,'moving_jaw_so101_v1.stl',lambda v:v+[0,0,.0189])])
v=np.load('cam.npy')
def ray(u,z,c=v): d=np.array([(u[0]-320)/c[0],(u[1]-240)/c[0],1])@rot(c[1:4]); return (c[4:7]+d*(z-c[6])/d[2])[:2]
RIM=-.0024+.080; R0=np.array([ray(u,RIM) for u in C2[:4]]); X=front(); st=np.array([np.nanmedian(X[b[i]:b[i]+30],0) for i in range(N)]); en=np.array([np.nanmedian(X[b[i+1]-30:b[i+1]],0) for i in range(N)])
now=st[49,:2]+[-5,4.5]
def rim(xy): return np.array([ray(u+xy-now,RIM) for u in C2[:4]])
def sd(p,q):   # signed distance to the quad, >0 inside
    d=[]; 
    for i in range(4):
        a,c=q[i],q[(i+1)%4]; t=(c-a)/np.linalg.norm(c-a); n=np.array([-t[1],t[0]]); n=n if (q.mean(0)-a)@n>0 else -n; d.append((p-a)@n)
    return np.min(d,0),np.argmin(d,0)
W=['BL-BR(back)','BR-FR(right)','FR-FL(front)','FL-BL(left)']; rows=[]
if __name__=='__main__':
    for i in range(N):
        q=rim(st[i,:2]); g,r=EV[i]['grasp'],EV[i]['release']; k=np.arange(b[i]+int(g*30)+6,b[i+1]); s,f,m,_=fk(S[k]); pts=np.concatenate([f,m],1); low=pts[...,2].min(1); d,w=sd(s[:,:2],q); kr=b[i]+int(r*30)-k[0]
        pd,_=sd(pts[...,:2],q); ring=np.abs(pd)<.003; z=np.where(ring,pts[...,2],np.inf).min(1)-RIM   # lowest gripper point over the wall
        ins=np.where(d>0)[0]; a=ins[ins<kr][0] if (ins<kr).any() else kr; o=ins[-1]
        ball=low-.011-RIM     # held ball hangs about 11 mm below the finger
        cr=slice(max(0,a-3),a+4)
        mv=X[k]; j=np.nanmax(np.linalg.norm(mv[:,:2]-st[i,:2],axis=1)); 
        pre,post=z[:kr],z[kr:]; ia=int(np.argmin(pre)); ib=int(np.argmin(post))+kr
        rows.append([i,(low[cr].min()-RIM)*1e3,ball[cr].min()*1e3,w[a],d[kr]*1e3,(low[kr]-RIM)*1e3,(s[kr,0]-q[:,0].mean())*1e3,(s[kr,1]-q[:,1].mean())*1e3,pre.min()*1e3,(k[ia]-b[i])/30,post.min()*1e3,(k[ib]-b[i])/30,(low[max(o-3,0):o+4].min()-RIM)*1e3,w[o],*(en[i,:2]-st[i,:2]),j,*P[i],*st[i,:2],en[i,2]])
    a=np.array(rows,float); np.save('rows.npy',a)
    h='ep crossLow crossBall crossWall relGap relLow relDx relDy preMin t postMin t exitLow exitWall dBx dBy maxshift px py bx0 by0'.split(); print(' '.join(f'{x:>8}' for x in h))
    for x in a: print(' '.join(f'{y:8.1f}' for y in x[:21]))
    for nm,sel in (('idx0-20',a[:,0]<21),('idx21-49',a[:,0]>=21),('all',a[:,0]>=0)): print(nm,'median',np.median(a[sel][:,[1,2,4,5,8,10,12]],0),'p10',np.percentile(a[sel][:,[1,2,4,5,8,10,12]],10,axis=0))
