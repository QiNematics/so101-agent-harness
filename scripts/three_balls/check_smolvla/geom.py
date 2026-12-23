# ball places (table cm), colours, recorded states/actions and motion onset for every episode (CPU only)
import os,sys; H=os.path.expanduser('~/three_balls/'); sys.path.insert(0,H+'check_round4'); os.chdir(H+'check_round4')
import over,numpy as np
from over import *
on=np.array([next((k for k in range(L[i]) if np.abs(S[b[i]+k,:5]-S[b[i],:5]).max()>2),0) for i in range(N)])
np.savez(H+'check_smolvla/geom.npz',T=T,Q=Q,tgt=tgt,b=b,S=S,A=A,on=on,re=re_,an=an,grasp=np.array([EV[i]['grasp'] for i in range(N)]))
print(N,'nan balls',np.where(np.isnan(T).any((1,2)))[0],'onset s: median',np.median(on[50:])/30,'min',on[50:].min()/30,'max',on[50:].max()/30)
