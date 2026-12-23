from offline import *
import glob,cv2
q=np.load('pose_now.npy'); im={c:cv2.imread(sorted(glob.glob(f'{c}_1*.png'))[-1])[...,::-1].copy() for c in ('front','wrist')}
p=pred({'observation.state':q.astype(np.float32),'observation.images.wrist':im['wrist'],'observation.images.front':im['front']})
print(J); print('pose now    ',q); print('first action',p[0]); print('difference  ',p[0]-q); print('largest gap to present pose within chunk',np.abs(p-q).max(0))
for k in (0,15,30,45,60,75,90,99): print(k,p[k])
