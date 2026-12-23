import av,os,glob
from concurrent.futures import ProcessPoolExecutor
import pandas as pd
r=os.environ['DATA_ROOT']
def c(f):
    with av.open(f) as v: return f,sum(1 for _ in v.decode(video=0))
if __name__=='__main__':
    n={os.path.basename(f)[:8]:len(pd.read_parquet(f)) for f in glob.glob(r+'/data/**/*.parquet',recursive=True)}; print('data rows',n)
    with ProcessPoolExecutor(3) as p:
        for f,k in p.map(c,sorted(glob.glob(r+'/videos/**/*.mp4',recursive=True))): print(f[len(r)+8:],k, 'OK' if k==n[os.path.basename(f)[:8]] else 'MISMATCH')
