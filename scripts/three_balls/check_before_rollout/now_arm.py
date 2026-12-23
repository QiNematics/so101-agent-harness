import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls')); sys.path.insert(0,os.path.expanduser('~/three_balls/check_pink_batch3'))
import numpy as np
from compare_arms import make_buses,check,read,JOINTS
from common import S,b
b_=make_buses()[1]
try:
    b_.connect(); check('follower',b_)
    print('voltage V',{k:v/10 for k,v in b_.sync_read('Present_Voltage',normalize=False,num_retry=3).items()})
    p=read(b_)
finally: b_.disconnect(disable_torque=False)
f=S[b[21:50]]; q=np.array([p[j] for j in JOINTS]); np.save('pose_now.npy',q)
for j,x,lo,hi,m in zip(JOINTS,q,f.min(0),f.max(0),np.median(f,0)): print(f'{j:14}{x:7.1f}  range {lo:6.1f}..{hi:6.1f} median {m:6.1f}  outside {max(lo-x,x-hi,0):.1f}')
