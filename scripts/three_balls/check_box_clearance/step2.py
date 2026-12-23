from cam import *
print(P.shape); T=fk(S[gk])[0]; ok=np.ones(N,bool)
# plane homography start: camera opposite the arm, looking back and down
best=None
for h in (.35,.5,.7):
  for tilt in (.4,.7,1.):
    for sx in (.55,.75,.95):
        c=np.array([sx,.1,h]); z=np.array([.35,.1,0])-c; z/=np.linalg.norm(z); x=np.array([0,1.,0]); x-=x@z*z; x/=np.linalg.norm(x)
        for sg in (1,-1):
            R0=np.array([sg*x,np.cross(z,sg*x),z]); a=np.arccos(np.clip((np.trace(R0)-1)/2,-1,1)); w=np.array([R0[2,1]-R0[1,2],R0[0,2]-R0[2,0],R0[1,0]-R0[0,1]])*a/(2*np.sin(a)+1e-9)
            def f(v,ok=ok): 
                e=(proj(v,T[ok])-P[ok]); n=np.linalg.norm(e,axis=1,keepdims=True); return (e*np.sqrt(np.minimum(1,12/np.maximum(n,1e-9)))).ravel()
            try: v,r=lm(f,np.array([600,*w,*c]),60)
            except Exception: continue
            if v[0]>200 and np.isfinite(r@r) and (best is None or r@r<best[0]): best=(r@r,v)
v=best[1]; e=np.linalg.norm(proj(v,T)-P,axis=1); print('camera f %.0f'%v[0],'pos mm',v[4:7]*1e3,'reprojection px median %.1f max %.1f'%(np.median(e),e.max()),'worst',np.argsort(-e)[:5],np.sort(-e)[:5])
np.save('cam.npy',v)
def full(z,zt=-.0024,wb=2.):
    r1=(proj(z[:7],T)-P); n=np.linalg.norm(r1,axis=1,keepdims=True); r1=(r1*np.sqrt(np.minimum(1,12/np.maximum(n,1e-9)))).ravel(); return np.r_[r1,wb*(proj(z[:7],boxpts(z[7:],zt))-C2).ravel()]
for zt in (-.0024,.005):
  B_=None
  for a0 in np.arange(0,2*np.pi,np.pi/4):
    for hh in (.08,.12):
        try: z,r=lm(lambda q:full(q,zt),np.r_[v,.33,.22,a0,.13,.13,hh],80)
        except Exception: continue
        if np.isfinite(r@r) and min(z[10:])>0.02 and (B_ is None or r@r<B_[0]): B_=(r@r,z)
  z=B_[1]; print('table z',zt,'cost',B_[0],'f %.0f'%z[0],'cam mm',z[4:7]*1e3,'box centre mm',z[7:9]*1e3,'yaw %.0f'%np.degrees(z[9]),'w d H mm',z[10:]*1e3,'corner err',np.linalg.norm(proj(z[:7],boxpts(z[7:],zt))-C2,axis=1)); 
  e=np.linalg.norm(proj(z[:7],T)-P,axis=1); print('  ball px err median %.1f p90 %.1f max %.1f'%(np.median(e),np.percentile(e,90),e.max()))
  if zt<0: np.save('camall.npy',z)
