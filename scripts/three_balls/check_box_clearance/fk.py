"""Forward kinematics from the SO-101 model file, numpy only. Opens no port, camera or GPU."""
import os,re,numpy as np
D=os.path.expanduser('~/projects/so101-house-drawing-source-2026-12-23/final_0308/so101_house_sim/model/')
def q2R(q):
    w,x,y,z=np.array(q)/np.linalg.norm(q)
    return np.array([[1-2*(y*y+z*z),2*(x*y-z*w),2*(x*z+y*w)],[2*(x*y+z*w),1-2*(x*x+z*z),2*(y*z-x*w)],[2*(x*z-y*w),2*(y*z+x*w),1-2*(x*x+y*y)]])
B=[([.0388353,0,.0624],[0,0,-1,0]),([-.0303992,-.0182778,-.0542],[.5,-.5,-.5,-.5]),([-.11257,-.028,0],[.707107,0,0,.707107]),([-.1349,.0052,0],[.707107,0,0,-.707107]),([0,-.0611,.0181],[.0172091,-.0172091,.706897,.706897])]
JAW=([.0202,.0188,-.0234],[.707107,.707107,0,0]); SITE=np.array([-.0079,-.000218,-.0981274])
def stl(n):
    b=open(D+'assets/'+n,'rb').read(); k=int.from_bytes(b[80:84],'little')
    v=np.frombuffer(b[84:],dtype=np.dtype([('n','<f4',3),('v','<f4',(3,3)),('a','<u2')]),count=k)['v'].reshape(-1,3).astype(float); return np.unique(v.round(4),axis=0)
def scale(v): return v/1000 if np.abs(v).max()>5 else v
FOL=scale(stl('wrist_roll_follower_so101_v1.stl'))@q2R([0,1,0,0]).T+[0,-.000218,.00095]; MJ=scale(stl('moving_jaw_so101_v1.stl'))+[0,0,.0189]
def extreme(v,n=400):   # keep only support points in many directions
    r=np.random.default_rng(0).normal(size=(n,3)); return v[np.unique((v@r.T).argmax(0))]
FOLh,MJh=extreme(FOL),extreme(MJ)
OFF=np.array([0,-1.91,-7.17,0,0]); LO,HI=-.174533,1.745329
def fk(S,off=OFF):
    """S: (n,6) recorded state. Returns site xyz (n,3), hull points of the fixed and the moving finger (n,k,3), in m."""
    q=np.radians(S[:,:5]+off); g=LO+S[:,5]/100*(HI-LO); n=len(S); R=np.tile(np.eye(3),(n,1,1)); p=np.zeros((n,3))
    def rot(a): c,s,o,i=np.cos(a),np.sin(a),0*a,0*a+1; return np.stack([c,-s,o,s,c,o,o,o,i],-1).reshape(n,3,3)
    for j,(t,u) in enumerate(B): p=p+R@np.array(t); R=R@q2R(u)@rot(q[:,j])
    pj=p+R@np.array(JAW[0]); Rj=R@q2R(JAW[1])@rot(g)
    return p+R@SITE, p[:,None]+FOLh@R.transpose(0,2,1), pj[:,None]+MJh@Rj.transpose(0,2,1), R
