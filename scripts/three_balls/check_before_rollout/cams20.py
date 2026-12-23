import cv2,os,time,threading,numpy as np
def run(n,k):
    c=cv2.VideoCapture(os.environ[k],cv2.CAP_V4L2); c.set(6,cv2.VideoWriter.fourcc(*'MJPG')); c.set(3,640); c.set(4,480); c.set(5,30)
    for _ in range(60): c.read()
    t=[time.time()]; bad=0; im=None
    while t[-1]-t[0]<20 and bad<20:
        r,f=c.read(); bad+=not r; im=f if r else im; t.append(time.time())
    c.release(); d=np.diff(t)*1e3; print(n,'fps %.1f'%(len(d)/(t[-1]-t[0])),'longest gap ms %.0f'%d.max(),'bad',bad)
    cv2.imwrite(f'{n}_{time.strftime("%H%M%S")}.png',im)
T=[threading.Thread(target=run,args=a) for a in (('front','FRONT_CAM'),('wrist','WRIST_CAM'))]
[t.start() for t in T]; [t.join() for t in T]
