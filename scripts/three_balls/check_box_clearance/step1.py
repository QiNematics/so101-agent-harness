import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls/check_pink_batch3'))
from common import *; from fk import *
np.set_printoptions(precision=0,suppress=True,linewidth=200)
print('follower mesh extent',FOL.min(0),FOL.max(0),'hull',len(FOLh),len(MJh))
s,f,m,R=fk(np.zeros((1,6))); print('zero pose tip mm',s[0]*1e3)
for i in range(0,50,7):
    e=events(i); g=e['grasp'] if e['grasp']==e['grasp'] else 15.1; r=e['release']; k=np.array([b[i]+int(g*30)+6,b[i]+int(r*30)])
    s,f,m,R=fk(S[k]); low=np.minimum(f[...,2].min(1),m[...,2].min(1)); print(i,'grasp tip',s[0]*1e3,'low',low[0]*1e3,'| release tip',s[1]*1e3,'low',low[1]*1e3)
