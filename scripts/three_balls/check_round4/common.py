import os,glob,numpy as np,pandas as pd
r=os.environ['DATA_ROOT']; rd=lambda p:pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(r+p,recursive=True)))
e=rd('/meta/episodes/**/*.parquet').sort_values('episode_index'); d=rd('/data/**/*.parquet').sort_values('index'); L=e['length'].tolist(); b=np.cumsum([0]+L); N=len(L); N0=121; NEW=range(N0,N)
S=np.stack(d['observation.state']).astype(float); A=np.stack(d['action']).astype(float)
def events(i):
    g=S[b[i]:b[i+1],5]; pan=S[b[i]:b[i+1],0]; k=np.arange(len(g))
    op=(np.where((g[1:]>10)&(g[:-1]<=10))[0]+1)/30; cl=(np.where((g[1:]<12)&(g[:-1]>=12))[0]+1)/30
    box=np.where(pan<-30)[0]; tb=box[0]/30 if len(box) else np.nan        # arm reaches the box side
    gr=[t for t in cl if not t>=tb]; rl=[t for t in op if t>=tb]
    if not gr and len(cl): gr=[cl[0]]
    sp=np.abs(np.diff(S[b[i]:b[i+1],:],axis=0)).max(1)*30; m=np.where(sp>5)[0]
    return dict(op=op,cl=cl,tbox=tb,grasp=gr[-1] if gr else np.nan,release=rl[0] if rl else np.nan,idle0=m[0]/30 if len(m) else L[i]/30,idle1=(L[i]-2-m[-1])/30 if len(m) else L[i]/30)

def newfiles(cam):
    import av
    fs=sorted(glob.glob(f'{r}/videos/observation.images.{cam}/**/*.mp4',recursive=True)); n=0; 
    for k,f in enumerate(fs):
        if n==b[N0]: return fs[k:]
        with av.open(f) as v: n+=v.streams.video[0].frames
        assert n<=b[N0],(f,n,b[N0])
