import cv2,os,time,sys
for n,k in (('front','FRONT_CAM'),('wrist','WRIST_CAM')):
    c=cv2.VideoCapture(os.environ[k],cv2.CAP_V4L2)
    c.set(cv2.CAP_PROP_FOURCC,cv2.VideoWriter.fourcc(*'MJPG')); c.set(3,640); c.set(4,480); c.set(5,30)
    t=time.time(); ok=0; bad=0; im=None
    while time.time()-t<6:                      # let auto exposure settle
        r,f=c.read()
        if r: ok+=1; im=f
        else: bad+=1; time.sleep(.05)
        if bad>20: break
    print(time.strftime('%T'),n,'frames',ok,'bad',bad,'fps %.1f'%(ok/(time.time()-t)),None if im is None else im.shape)
    c.release()
    if im is not None: cv2.imwrite(f'{n}_{time.strftime("%H%M%S")}.png',im)
