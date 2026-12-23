import av; from common import *; import sys; sys.path.insert(0,os.path.expanduser('~/three_balls')); import layout_view as V
Y=V.Layout(); n=int(b[103]); want={}
for i in NEW:
    R=int(events(i)['release']*30)
    for nm,k in (('start',5),('end',L[i]-5)): want[b[i]+k]=(i,nm)
o={}
for f in sorted(glob.glob(f'{r}/videos/observation.images.front/**/*.mp4',recursive=True))[11:]:
    with av.open(f) as v:
        v.streams.video[0].thread_type='AUTO'
        for x in v.decode(video=0):
            if n in want: o[want[n]]=Y.measure(x.to_ndarray(format='bgr24'))
            n+=1
for i in NEW: print(i+1,'box end-start cm',(o[i,'end']['box'][0]-o[i,'start']['box'][0]).round(2),'mat',(o[i,'end']['mat'][0]-o[i,'start']['mat'][0]).round(2))
