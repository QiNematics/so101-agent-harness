"""Offline instruction test: same image, state and noise with each colour text. No robot.
usage: test_text.py CHECKPOINT OUT.npz [max_episodes]   (DEVICE=cpu possible, DEADLINE=HH:MM stops cleanly)"""
import os,sys,json,time,numpy as np,torch
from lerobot.datasets import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
H=os.path.expanduser('~/three_balls/'); ck,out=sys.argv[1],sys.argv[2]; dev=os.environ.get('DEVICE','cuda'); dl=os.environ.get('DEADLINE','99:99')
g=np.load(H+'check_smolvla/geom.npz'); T,tgt,b,S,A,on=[g[k] for k in ('T','tgt','b','S','A','on')]; N=len(tgt); SEEDS=int(os.environ.get('SEEDS',4))
from lerobot.configs.policies import PreTrainedConfig
c=PreTrainedConfig.from_pretrained(ck); c.device=dev
pol=SmolVLAPolicy.from_pretrained(ck,config=c).to(dev).eval(); ren=json.loads(os.environ['RENAME'])
pre,post=make_pre_post_processors(c,pretrained_path=ck,preprocessor_overrides={'device_processor':{'device':dev}})
ds=LeRobotDataset(os.environ['DATASET'],root=os.environ['DATA_ROOT']); TX=[f'Put the {c_} ball into the box' for c_ in ('pink','blue','green')]
C=dict(half=lambda i:15,onset=lambda i:max(on[i]-1,0),moving=lambda i:on[i]+15); gen=torch.Generator().manual_seed(0); nz=torch.randn(SEEDS,50,32,generator=gen)
eps=list(range(50,N))+list(range(50)); eps=eps if len(sys.argv)<4 else eps[:int(sys.argv[3])]; P=np.full((len(C),N,3,SEEDS,50,6),np.nan,np.float32); Ls=np.full((len(C),N,3),np.nan); t0=time.time()
for i in eps:
    if time.strftime('%H:%M')>=dl: print('deadline, stopped before ep',i); break
    for q,(nm,f) in enumerate(C.items()):
        k=int(b[i]+f(i)); x=ds[k]; n=3*SEEDS
        def batch(extra={}):
            o={ren.get(a,a):v[None].repeat(n,*[1]*v.ndim) for a,v in x.items() if a.startswith('observation')}; o['task']=[t for t in TX for _ in range(SEEDS)]; o.update(extra); return pre(o)
        noise=nz.repeat(3,1,1).to(dev)
        with torch.inference_mode():
            a=post(pol.predict_action_chunk(batch(),noise=noise.clone())).float().cpu().numpy(); P[q,i]=a.reshape(3,SEEDS,50,6)
            j=np.minimum(np.arange(k,k+50),b[i+1]-1); act=torch.tensor(A[j],dtype=torch.float32)[None].repeat(n,1,1)
            l,_=pol.forward(batch({'action':act}),noise=noise.clone(),time=torch.full((n,),.95,device=dev),reduction='none'); Ls[q,i]=l.float().cpu().numpy().reshape(3,SEEDS).mean(1)
np.savez(out,P=P,Ls=Ls); print('frames x conditions done',int(np.isfinite(Ls[0,:,0]).sum()),'x',len(C),'s',round(time.time()-t0))
