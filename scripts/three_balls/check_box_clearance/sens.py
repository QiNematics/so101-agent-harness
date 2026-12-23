# how much do the conclusions depend on the zero offsets: refit camera and box for other offsets
import fk as F, numpy as np, sys
F.OFF=np.array([0,float(sys.argv[1]),float(sys.argv[2]),0,0]); F.fk.__defaults__=(F.OFF,)
import cam; from cam import *
v0=np.load('cam.npy'); T=fk(S[gk])[0]
def f(c): q=proj(c,T)-P; n=np.linalg.norm(q,axis=1,keepdims=True); return (q*np.sqrt(np.minimum(1,12/np.maximum(n,1e-9)))).ravel()
c,_=lm(f,v0.copy(),80); err=np.median(np.linalg.norm(proj(c,T)-P,axis=1)); s_,f_,m_,_=fk(S[gk]); zt=np.median(np.minimum(f_[...,2].min(1),m_[...,2].min(1)))-.011
def ray(u,z): d=np.array([(u[0]-320)/c[0],(u[1]-240)/c[0],1])@rot(c[1:4]); return (c[4:7]+d*(z-c[6])/d[2])[:2]
g=[ray(C2[4],zt),ray(C2[5],zt)]; Hs=np.arange(.04,.2,.001); e=[np.linalg.norm(ray(C2[3],zt+H)-g[0])+np.linalg.norm(ray(C2[2],zt+H)-g[1]) for H in Hs]; H=Hs[int(np.argmin(e))]
kr=np.array([b[i]+int(EV[i]['release']*30) for i in range(N)]); _,f2,m2,_=fk(S[kr]); lo=np.minimum(f2[...,2].min(1),m2[...,2].min(1))
print('offset',F.OFF[1:3],'px err %.1f table %.0f box height %.0f mm, finger at release minus rim median %.0f mm'%(err,zt*1e3,H*1e3,(np.median(lo)-zt-H)*1e3))
