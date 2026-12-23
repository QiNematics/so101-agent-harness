import os,sys,logging,numpy as np,torch
from lerobot.datasets import LeRobotDataset
import lerobot.scripts.lerobot_record as rec
root=sys.argv[1]; R='local/so101_three_balls'
ds=LeRobotDataset.resume(R,root=root,streaming_encoding=True,encoder_threads=2,image_writer_processes=0,image_writer_threads=8)
print('resumed: episodes',ds.num_episodes,'frames',ds.num_frames)
src=LeRobotDataset(R,root=os.path.dirname(root)+'/copy'); a=int(src.meta.episodes['dataset_from_index'][102])
for k in range(90):
    x=src[a+k]; f={c:(x[c].permute(1,2,0).numpy()*255).round().astype(np.uint8) for c in x if 'images' in c}
    f.update({c:x[c].numpy().astype(np.float32) for c in ('action','observation.state')}); f['task']=x['task']; ds.add_frame(f)
ds.save_episode(); ds.finalize()
d=LeRobotDataset(R,root=root); y=d[len(d)-1]; z=d[122613]; print('after test episode:',d.num_episodes,len(d),y['task'],int(y['episode_index']),{c:tuple(y[c].shape) for c in y if 'images' in c},'old last frame still loads',int(z['episode_index']))
