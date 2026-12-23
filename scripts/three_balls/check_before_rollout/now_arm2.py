import sys,os,time; sys.path.insert(0,os.path.expanduser('~/three_balls')); sys.path.insert(0,os.path.expanduser('~/three_balls/check_pink_batch3'))
import numpy as np
from compare_arms import make_buses,check,read,JOINTS
from common import S,b
B=make_buses()[1]
try:
    B.connect(); check('follower',B)
    for j in JOINTS:
        bad=0; t=time.time()
        for _ in range(200):
            try: B.read('Present_Position',j,num_retry=0)
            except Exception as e: bad+=1; err=str(e)[:100]
        print(f'{j:14} failed {bad}/200 in {time.time()-t:.1f}s  V {B.read("Present_Voltage",j,normalize=False,num_retry=3)/10}  T {B.read("Present_Temperature",j,normalize=False,num_retry=3)} C',err if bad else '')
    p=read(B); time.sleep(5); p2=read(B)
finally: B.disconnect(disable_torque=False)
f=S[b[21:50]]; q=np.array([p2[j] for j in JOINTS]); np.save('pose_now.npy',q)
for j,x,lo,hi,m in zip(JOINTS,q,f.min(0),f.max(0),np.median(f,0)): print(f'{j:14} first {p[j]:7.1f} 5s later {x:7.1f}  range {lo:6.1f}..{hi:6.1f} median {m:6.1f}  outside {max(lo-x,x-hi,0):.1f}')
