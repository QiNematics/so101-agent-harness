import os,time
from lerobot.datasets import LeRobotDataset
ds=LeRobotDataset(os.environ['DATASET'],root=os.environ['DATA_ROOT']); print('LeRobotDataset ok',len(ds),ds.num_episodes)
for i in [k for a,b in zip(ds.meta.episodes['dataset_from_index'],ds.meta.episodes['dataset_to_index']) for k in (a,(a+b)//2,b-1)]:
    x=ds[i]; print(i,int(x['episode_index']),x['task'],{k:tuple(v.shape) for k,v in x.items() if 'images' in k})
