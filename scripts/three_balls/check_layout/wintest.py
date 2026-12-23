"""Hidden window; the camera is replaced by a recorded video. Opens no camera."""
import sys,os,glob,time,threading; sys.path.insert(0,os.path.expanduser('~/three_balls')); import layout_view as V,cv2,tkinter as tk
mode=sys.argv[1]; vid=sorted(glob.glob(os.environ['DATA_ROOT']+'/videos/observation.images.front/**/*.mp4',recursive=True))[5]; real=cv2.VideoCapture; T=tk.Tk; log=[]
class Cap:
    def __init__(s,*a): s.c=real(vid); s.n=0; s.rel=False; log.append(s)
    def isOpened(s): return True
    def set(s,*a): return True
    def read(s): time.sleep(1/30); s.n+=1; return (False,None) if mode=='lost' and s.n>60 else s.c.read()
    def release(s): s.rel=True
class Hid(T):
    def __init__(s): super().__init__(); s.withdraw(); s.k={}; s.after(1500,lambda:s.k['<space>'](None)); s.after(3000,lambda:os.kill(os.getpid(),2 if mode=='int' else 15) if mode in('term','int') else s.k['q'](None) if mode=='q' else None)
    def bind(s,k=None,f=None,*a): s.k[k]=f; return super().bind(k,f,*a)
    def lift(s,*a): pass
    def focus_force(s): pass
V.tk.Tk=Hid; V.cv2.VideoCapture=Cap; V.check_free=lambda p:None; os.environ['FRONT_CAM']='/none'; n=[0]; b=[0]; d=V.Layout.draw
def draw(s,f,r,bl): n[0]+=1; b[0]+=bl; return d(s,f,r,bl)
V.Layout.draw=draw; sys.argv=['x']; t=time.time()
try: V.main()
except SystemExit as e: print('message:',e)
print(mode,'closed after %.1fs, drawn %d, blended %d, frames read %d, camera released %s'%(time.time()-t,n[0],b[0],log[0].n,log[0].rel))
