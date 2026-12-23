"""Offline only: recorded observations -> trained ACT -> compare with recorded actions."""
import sys,os; sys.path.insert(0,os.path.expanduser('~/three_balls/check_pink_batch3'))
import time,numpy as np,torch
from common import S,A,b,L,events
from lerobot.datasets import LeRobotDataset
from lerobot.configs import PreTrainedConfig
from lerobot.policies import get_policy_class,make_pre_post_processors,prepare_observation_for_inference
M=os.path.expanduser('~/three_balls/train/act_pink/checkpoints/last/pretrained_model')
cfg=PreTrainedConfig.from_pretrained(M); cfg.pretrained_path=M
pol=get_policy_class(cfg.type).from_pretrained(M,config=cfg).to('cuda').eval()
pre,post=make_pre_post_processors(policy_cfg=cfg,pretrained_path=M,preprocessor_overrides={'device_processor':{'device':'cuda'}})
ds=LeRobotDataset(os.environ['DATASET'],root=os.environ['DATA_ROOT'])
J=['pan','lift','elbow','wflex','wroll','grip']; np.set_printoptions(precision=1,suppress=True,linewidth=200)
print('chunk',cfg.chunk_size,'n_action_steps',cfg.n_action_steps,'ensemble',cfg.temporal_ensemble_coeff)
times=[]
def obs(g):
    x=ds[int(g)]; o={'observation.state':x['observation.state'].numpy()}
    for k in ('wrist','front'):
        o[f'observation.images.{k}']=(x[f'observation.images.{k}'].permute(1,2,0)*255).round().to(torch.uint8).numpy()
    return o
def pred(o):
    torch.cuda.synchronize(); t=time.perf_counter()
    with torch.inference_mode():
        q=pre(prepare_observation_for_inference(dict(o),torch.device('cuda'),'Put the pink ball into the box','so_follower'))
        a=pol.predict_action_chunk(q)
        a=post(a).cpu().numpy()[0]
    times.append((time.perf_counter()-t)*1e3); return a
if __name__=='__main__':
    EP=[0,5,12,20,21,30,40,49]; res={}
    for i in EP:
        e=events(i); g,r=e['grasp'],e['release']; on=e['idle0']
        W={'start':np.array([0,.5,1]),'approach':np.linspace(on,g-1,6),'grasp':g+np.array([-.9,-.6,-.3,0,.3]),'release':r+np.array([-.9,-.6,-.3,0,.3])}
        print(f'ep{i} on {on:.1f} grasp {g:.1f} release {r:.1f}')
        for w,ts in W.items():
            for t in ts:
                k=int(np.clip(round(t*30),0,L[i]-1)); p=pred(obs(b[i]+k)); n=min(100,L[i]-k)
                res.setdefault(w,[]).append((i,np.abs(p[:n]-A[b[i]+k:b[i]+k+n]),p[0]-S[b[i]+k],p))
    print('first call %.0f ms, later median %.1f max %.1f'%(times[0],np.median(times[1:]),max(times[1:])))
    for w,x in res.items():
        for nm,sel in (('old rest 0-20',lambda i:i<21),('new rest 21-49',lambda i:i>=21),('all',lambda i:True)):
            e=np.concatenate([q[1] for q in x if sel(q[0])]); gp=np.array([q[2] for q in x if sel(q[0])])
            print(f'{w:9}{nm:15} MAE {e.mean(0)} p95 {np.percentile(e,95,axis=0)} max {e.max(0)} | first-action gap max {np.abs(gp).max(0)}')
    print('== start frame of all 50 episodes: gap of first action to state; motion inside the first chunk')
    G=[];mv=[];rm=[]
    for i in range(len(L)):
        p=pred(obs(b[i])); G.append(p[0]-S[b[i]]); mv.append(np.abs(p-p[0]).max(0)); rm.append(np.abs(A[b[i]:b[i]+100]-A[b[i]]).max(0))
    G=np.abs(G);mv=np.array(mv);rm=np.array(rm)
    print(J); print('gap median',np.median(G,0),'max',G.max(0),'argmax ep',G.argmax(0))
    print('largest arm-joint move within chunk, predicted, per ep',mv[:,:5].max(1)); print('recorded                                          ',rm[:,:5].max(1))
    print('== chunk joins every 100 steps on recorded observations: next first action minus last action of the previous chunk')
    D=[];F=[]
    for i in EP:
        last=None
        for k in range(0,L[i],100):
            p=pred(obs(b[i]+k)); F.append(np.abs(p[0]-S[b[i]+k]))
            if last is not None: D.append(np.abs(p[0]-last))
            last=p[-1]
    D=np.array(D);F=np.array(F); print('joins',len(D),'median',np.median(D,0),'p95',np.percentile(D,95,axis=0),'max',D.max(0)); print('first action vs state at those points max',F.max(0))
