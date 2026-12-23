import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls')); import layout_view as V,cv2,numpy as np
Y=V.Layout(); H=os.path.expanduser('~/three_balls/'); t=[]
for n,f in (('no.50 pink',H+'check_pink_batch3/first_front_ep49.jpg'),('17:24',H+'check_rollout1/front_spots.png'),('no.51 blue',H+'check_round1_blue/first_front_ep50.jpg'),('no.60 blue',H+'reference/front_round1.png')):
    im=cv2.imread(f); m=V.make_maps(im); y=m['yellow']; c=np.array([495,235.]) if n[3:5]=='50' or n=='17:24' else np.array([500,262.]); R=[]
    for a in np.radians(np.arange(0,360,4)):
        u=np.array([np.cos(a),np.sin(a)]); s=np.arange(55,160,.25); p=(c+s[:,None]*u).astype(np.float32); v=cv2.remap(y,p[None,:,0],p[None,:,1],1)[0]; k=np.where(v>.85*v.max())[0]; g=max(np.split(k,np.where(np.diff(k)>8)[0]+1),key=lambda z:v[z].max()); R.append(c+s[g].mean()*u)
    R=np.array(R,np.float32); print(n,'rim bbox',R.min(0).round(),R.max(0).round(),'area',round(cv2.contourArea(R)),'yellow median',np.median([y[int(q[1]),int(q[0])] for q in R]).round())
    cam=Y.box.camera
    for h in (.0776,.09,.10):   # true size on the plane for an assumed rim height
        s=V.Shape(R,R,h,cam,'box').table; hull=cv2.minAreaRect(s.astype(np.float32)); print('   height',h,'size cm',np.round(sorted(hull[1]),2),'centre',np.round(hull[0],2))
    z=cv2.resize(im[125:425,365:640],None,fx=2.4,fy=2.4); cv2.putText(z,n,(150,30),0,.9,(0,255,255),2); t.append(z)
cv2.imwrite('box_cmp.png',np.vstack([np.hstack(t[:2]),np.hstack(t[2:])]))
