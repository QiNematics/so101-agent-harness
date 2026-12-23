"""Predict the action chunk for every 5th recorded frame. Offline. usage: chunks.py <file index>"""
import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls/check_pink_batch3')); os.environ['CUDA_VISIBLE_DEVICES']=''
import numpy as np,torch,av,glob,time; from common import S,A,b,L; torch.set_num_threads(3)
from lerobot.configs import PreTrainedConfig
from lerobot.policies import get_policy_class,make_pre_post_processors
M=os.path.expanduser('~/three_balls/train/act_pink/checkpoints/last/pretrained_model'); cfg=PreTrainedConfig.from_pretrained(M); cfg.pretrained_path=M; cfg.device='cpu'
pol=get_policy_class(cfg.type).from_pretrained(M,config=cfg).to('cpu').eval(); pre,post=make_pre_post_processors(policy_cfg=cfg,pretrained_path=M,preprocessor_overrides={'device_processor':{'device':'cpu'}}); T0=time.time()
f=int(sys.argv[1]); r=os.environ['DATA_ROOT']; fs=sorted(glob.glob(r+'/data/**/*.parquet',recursive=True)); import pandas as pd
n0=sum(len(pd.read_parquet(x,columns=['index'])) for x in fs[:f]); n=len(pd.read_parquet(fs[f],columns=['index']))
def frames(cam):
    p=sorted(glob.glob(f'{r}/videos/observation.images.{cam}/**/*.mp4',recursive=True))[f]
    with av.open(p) as v:
        v.streams.video[0].thread_type='AUTO'
        for j,x in enumerate(v.decode(video=0)):
            if (n0+j)%5==0: yield n0+j,x.to_ndarray(format='rgb24')
def run(I,W,F):
    o={'observation.state':torch.from_numpy(S[I].astype(np.float32)),'task':['Put the pink ball into the box']*len(I)}
    for k,x in (('wrist',W),('front',F)): o[f'observation.images.{k}']=(torch.from_numpy(np.stack(x)).float()/255).permute(0,3,1,2).contiguous()
    with torch.inference_mode(): return post(pol.predict_action_chunk(pre(o))).cpu().numpy()
NMAX=int(sys.argv[2]) if len(sys.argv)>2 else 10**9
I=[];W=[];F=[];out=[];idx=[]
for (i,w),(j,x) in zip(frames('wrist'),frames('front')):
    assert i==j; I.append(i);W.append(w);F.append(x)
    if len(idx)+len(I)>=NMAX: break
    if len(I)==16: out.append(run(I,W,F)); idx+=I; I,W,F=[],[],[]
if I: out.append(run(I,W,F)); idx+=I
out=np.concatenate(out); idx=np.array(idx); print(f,'frames',len(idx),'of',n,'first action minus state, median',np.median(np.abs(out[:,0]-S[idx]),0).round(1),'%.0f s'%(time.time()-T0))
np.savez(f'chunks_{f}.npz',idx=idx,c=out.astype(np.float32))
