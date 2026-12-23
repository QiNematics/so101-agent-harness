"""Decode one camera's video fully: repeats, sharpness, brightness, motion, contact sheets."""
import av,sys,os,glob,cv2,numpy as np,pandas as pd
cam=sys.argv[1]; r=os.environ['DATA_ROOT']; out=os.path.dirname(os.path.abspath(__file__))
e=pd.concat(pd.read_parquet(f) for f in sorted(glob.glob(r+'/meta/episodes/**/*.parquet',recursive=True))).sort_values('episode_index'); L=e['length'].tolist(); b=np.cumsum([0]+L)
want={}
for i,n in enumerate(L):
    for j,k in enumerate(np.linspace(0,n-1,30).round().astype(int)): want[b[i]+k]=(i,j,k)
rows=[];tiles={i:[None]*30 for i in range(len(L))};prev=None;n=0;firsts={}
T0=0.
for vf in sorted(glob.glob(f'{r}/videos/observation.images.{cam}/**/*.mp4',recursive=True)):
  n0=n
  with av.open(vf) as v:
      v.streams.video[0].thread_type='AUTO'
      pts=[]
      for f in v.decode(video=0):
          im=f.to_ndarray(format='bgr24'); g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); s=cv2.resize(g,(160,120),interpolation=cv2.INTER_AREA).astype(np.int16)
          d=np.nan if prev is None else float(np.abs(s-prev).mean()); mx=np.nan if prev is None else int(np.abs(s-prev).max())
          rows.append((n,T0+float(f.time),d,mx,cv2.Laplacian(g,cv2.CV_64F).var(),g.mean())); prev=s
          if n in want:
              i,j,k=want[n]; t=cv2.resize(im,(400,300)); cv2.putText(t,f'ep{i} {k/30:.1f}s',(8,28),0,.9,(0,255,255),2); tiles[i][j]=t
          if n in b[:-1]: firsts[int(np.where(b==n)[0][0])]=im; 
          n+=1
  print(cam,os.path.basename(vf),'frames',n-n0); T0+=(n-n0)/30
df=pd.DataFrame(rows,columns=['i','t','diff','maxdiff','sharp','bright']); df['ep']=np.searchsorted(b,df.i,side='right')-1; df.to_csv(f'{out}/{cam}_frames.csv',index=False)
print(cam,'decoded',n,'table',b[-1],'pts increasing',bool((df.t.diff().dropna()>0).all()),'max pts step ms',round(df.t.diff().max()*1000,1))
for i in range(len(L)):
    q=df[df.ep==i].iloc[1:]; still=(q['maxdiff']<=1).to_numpy(); runs=[];c=0
    for k,x in enumerate(still):
        c=c+1 if x else 0
        if c>=1 and (k==len(still)-1 or not still[k+1]): runs.append((round((k-c+2)/30,2),c))
    big=sorted(runs,key=lambda x:-x[1])[:4]
    print(f' ep{i} near-identical frames {still.sum()} longest runs(start s,len) {big} | sharp med {q.sharp.median():.0f} p5 {q.sharp.quantile(.05):.0f} min {q.sharp.min():.0f} | bright med {q.bright.median():.1f} range {q.bright.min():.1f}-{q.bright.max():.1f} max step {q.bright.diff().abs().max():.1f}')
    h=np.vstack([np.hstack(tiles[i][k:k+5]) for k in range(0,30,5)]); cv2.imwrite(f'{out}/sheet_{cam}_ep{i}.jpg',h,[1,88]); cv2.imwrite(f'{out}/first_{cam}_ep{i}.jpg',firsts[i])
