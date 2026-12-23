"""Repeated camera frames: a frame counts as repeated when its difference to the previous one is far below both neighbours' (moving) or near zero."""
import pandas as pd,numpy as np,sys,os
for base in ('../check_pink5','.'):
  for cam in ('wrist','front'):
    d=pd.read_csv(f'{base}/{cam}_frames.csv')
    for ep,g in d.groupby('ep'):
        x=g['diff'].to_numpy()[1:]; nb=np.minimum(np.r_[np.inf,x[:-1]],np.r_[x[1:],np.inf]); rep=(x<.25*nb)
        big=np.minimum(np.r_[0,x[:-1]],np.r_[x[1:],0])>.8  # neighbours clearly moving
        b=g['bright'].to_numpy()[1:]
        sec=[int(rep[k:k+30].sum()) for k in range(0,len(x),30)]
        print(base[-14:],cam,'ep',ep,'n',len(x),'repeats',int(rep.sum()),'unique fps ~%.1f'%(30*(1-rep.mean())),'| moving frames',int(big.sum()),'repeats there',int((rep&big).sum()),'| per sec',sec)
