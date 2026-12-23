from cam import *
v=np.load('cam.npy'); T=fk(S[gk])[0]
def ray(c,u,z): d=np.array([(u[0]-320)/c[0],(u[1]-240)/c[0],1])@rot(c[1:4]); return (c[4:7]+d*(z-c[6])/d[2])[:2]
def boxfit(c,zt=-.0024,H0=None):
    Hs=np.arange(.04,.2,.001); g=[ray(c,C2[4],zt),ray(c,C2[5],zt)]
    e=[np.linalg.norm(ray(c,C2[3],zt+H)-g[0])+np.linalg.norm(ray(c,C2[2],zt+H)-g[1]) for H in Hs]; H=Hs[int(np.argmin(e))]
    R=np.array([ray(c,u,zt+H) for u in C2[:4]]); return H,min(e),R,np.array(g)
H,e,R,g=boxfit(v); print('H mm',H*1e3,'mismatch mm',e*1e3/2); print('rim corners BL BR FR FL mm\n',R*1e3,'\nbottom FL FR\n',g*1e3)
print('sides mm',[np.linalg.norm(R[i]-R[(i+1)%4])*1e3 for i in range(4)],'centre',R.mean(0)*1e3)
# leave-out spread: refit the camera on random halves
rng=np.random.default_rng(1); L=[]
for _ in range(40):
    k=rng.choice(N,30,replace=False)
    def f(c): 
        q=proj(c,T[k])-P[k]; n=np.linalg.norm(q,axis=1,keepdims=True); return (q*np.sqrt(np.minimum(1,12/np.maximum(n,1e-9)))).ravel()
    try: c,_=lm(f,v.copy(),40); L.append([boxfit(c)[0]*1e3,*(boxfit(c)[2].mean(0)*1e3),c[0]])
    except Exception: pass
print('refit H, centre x, y, f: median',np.median(L,0),'p10',np.percentile(L,10,axis=0),'p90',np.percentile(L,90,axis=0))
