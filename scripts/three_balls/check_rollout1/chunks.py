"""Predict the action chunk for every 5th recorded frame. Offline. usage: chunks.py <file index>"""
import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls/check_before_rollout'))
from offline import *; import av,glob
f=int(sys.argv[1]); r=os.environ['DATA_ROOT']; fs=sorted(glob.glob(r+'/data/**/*.parquet',recursive=True)); import pandas as pd
n0=sum(len(pd.read_parquet(x,columns=['index'])) for x in fs[:f]); n=len(pd.read_parquet(fs[f],columns=['index']))
def frames(cam):
    p=sorted(glob.glob(f'{r}/videos/observation.images.{cam}/**/*.mp4',recursive=True))[f]
    with av.open(p) as v:
        v.streams.video[0].thread_type='AUTO'
        for j,x in enumerate(v.decode(video=0)):
            if (n0+j)%5==0: yield n0+j,x.to_ndarray(format='rgb24')
def run(I,W,F):
    o={'observation.state':torch.from_numpy(S[I].astype(np.float32)).cuda(),'task':['Put the pink ball into the box']*len(I)}
    for k,x in (('wrist',W),('front',F)): o[f'observation.images.{k}']=(torch.from_numpy(np.stack(x)).cuda().float()/255).permute(0,3,1,2).contiguous()
    with torch.inference_mode(): return post(pol.predict_action_chunk(pre(o))).cpu().numpy()
I=[];W=[];F=[];out=[];idx=[]
for (i,w),(j,x) in zip(frames('wrist'),frames('front')):
    assert i==j; I.append(i);W.append(w);F.append(x)
    if len(I)==32: out.append(run(I,W,F)); idx+=I; I,W,F=[],[],[]
if I: out.append(run(I,W,F)); idx+=I
out=np.concatenate(out); idx=np.array(idx); c=np.abs(pred(obs(idx[7]))-out[7]).max(); print(f,'frames',len(idx),'of',n,'check against single call, max deg',round(float(c),3))
np.savez(f'chunks_{f}.npz',idx=idx,c=out.astype(np.float32))
