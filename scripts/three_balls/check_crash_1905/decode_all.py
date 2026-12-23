import av,os,glob
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
r=os.environ['DATA_ROOT']
def c(f):
    with av.open(f) as v: return f,sum(1 for _ in v.decode(video=0))
if __name__=='__main__':
    n=sum(len(pd.read_parquet(f)) for f in glob.glob(r+'/data/**/*.parquet',recursive=True)); t={}
    with ProcessPoolExecutor(4) as p:
        for f,k in p.map(c,sorted(glob.glob(r+'/videos/**/*.mp4',recursive=True))): q=f[len(r)+8:]; print(q,k); c_=q.split('.')[-3] if 0 else ('front' if 'front' in q else 'wrist'); t[c_]=t.get(c_,0)+k
    print('data rows',n,'video frames',t,'OK' if set(t.values())=={n} else 'MISMATCH')
