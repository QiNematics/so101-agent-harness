import os,time
from lerobot.datasets import LeRobotDataset
ds=LeRobotDataset(os.environ['DATASET'],root=os.environ['DATA_ROOT']); print('LeRobotDataset ok',len(ds),ds.num_episodes)
for i in (0,896,897,1794,2179,3014,3910):
    x=ds[i]; print(i,int(x['episode_index']),x['task'],{k:tuple(v.shape) for k,v in x.items() if 'images' in k})
