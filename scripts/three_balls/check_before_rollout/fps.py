import cv2,os,time
for n,k in (('front','FRONT_CAM'),('wrist','WRIST_CAM')):
    c=cv2.VideoCapture(os.environ[k],cv2.CAP_V4L2); c.set(6,cv2.VideoWriter.fourcc(*'MJPG')); c.set(3,640); c.set(4,480); c.set(5,30)
    for _ in range(60): c.read()
    t=[time.time()]
    for _ in range(300): c.read(); t.append(time.time())
    import numpy as np; d=np.diff(t)*1e3
    print(time.strftime('%T'),n,'settled fps %.1f'%(300/(t[-1]-t[0])),'longest gap ms %.0f'%d.max(),'reported',c.get(5)); c.release()
