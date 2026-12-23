"""Offline check: reload a SmolVLA checkpoint, predict on dataset frames with each task text. No robot."""
import os,sys,time,json,torch
from lerobot.datasets import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
ck=sys.argv[1]; ren=json.loads(os.environ['RENAME'])
t=time.time(); pol=SmolVLAPolicy.from_pretrained(ck).to('cuda').eval(); print('reload s',round(time.time()-t,1),'params M',round(sum(p.numel() for p in pol.parameters())/1e6,1),'trainable M',round(sum(p.numel() for p in pol.parameters() if p.requires_grad)/1e6,1))
pre,post=make_pre_post_processors(pol.config,pretrained_path=ck)
ds=LeRobotDataset(os.environ['DATASET'],root=os.environ['DATA_ROOT']); frm=list(ds.meta.episodes['dataset_from_index'])
T=[f'Put the {c} ball into the box' for c in ('pink','blue','green')]; torch.manual_seed(0); noise=torch.randn(1,pol.config.chunk_size,pol.config.max_action_dim,device='cuda')
torch.cuda.reset_peak_memory_stats(); ms=[]
for ep,off in ((121,60),(122,60),(123,60),(134,60),(136,150),(144,60)):
    x=ds[int(frm[ep])+off]; out=[]
    for task in T:
        b={ren.get(k,k):v for k,v in x.items() if k.startswith('observation')}; b['task']=task; b=pre(b)
        torch.cuda.synchronize(); t=time.time()
        with torch.inference_mode(): a=pol.predict_action_chunk(b,noise=noise)
        torch.cuda.synchronize(); ms.append((time.time()-t)*1000); out.append(post(a).float().cpu()[0])
    gt=x['action']; o=torch.stack(out); assert torch.isfinite(o).all()
    print(f"idx {ep}+{off} text '{x['task']}' shape {tuple(o.shape)} | recorded now {[round(v,1) for v in gt.tolist()]} | step 0 pink {[round(v,1) for v in o[0,0].tolist()]} | step 49 pink/blue/green pan {[round(v,1) for v in o[:,49,0].tolist()]} lift {[round(v,1) for v in o[:,49,1].tolist()]} | mean abs diff between texts P-B {(o[0]-o[1]).abs().mean():.2f} P-G {(o[0]-o[2]).abs().mean():.2f}")
print('inference ms first',round(ms[0]),'median',round(sorted(ms)[len(ms)//2]),'peak torch MiB',torch.cuda.max_memory_allocated()//2**20)
