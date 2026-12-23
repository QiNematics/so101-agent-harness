from clear import *
a=np.load('rows.npy'); n=['crossLow','relGap','relLow','preMin','postMin','exitLow']; c=[1,4,5,8,10,12]
rk=lambda x:np.argsort(np.argsort(x)).astype(float); sp=lambda x,y:np.corrcoef(rk(x),rk(y))[0,1]
disp=np.hypot(a[:,14],a[:,15]); print('end displacement >=3 px (index)',[(int(i),round(d,1)) for i,d in zip(a[:,0],disp) if d>=3],' 2-3 px',[(int(i),round(d,1)) for i,d in zip(a[:,0],disp) if 2<=d<3]); print('px to mm at rim',np.linalg.norm(rim(now+[10,0])-rim(now),axis=1).mean()*100,np.linalg.norm(rim(now+[0,10])-rim(now),axis=1).mean()*100)
print('postMin of moved',np.sort(a[disp>=3,10]),'others median',np.median(a[disp<3,10])); print('spearman displacement vs',{k:round(sp(a[:,j],disp),2) for k,j in zip(n,c)})
G=a[:,0]<21; rng=np.random.default_rng(0)
for k,j in zip(n,c):
    d=np.median(a[G,j])-np.median(a[~G,j]); pm=[(lambda g:np.median(a[g,j])-np.median(a[~g,j]))(rng.permutation(G)) for _ in range(4000)]
    print(f'{k:9} median idx0-20 {np.median(a[G,j]):6.1f}  idx21-49 {np.median(a[~G,j]):6.1f}  p {np.mean(np.abs(pm)>=abs(d)-1e-9):.2f} | spearman with pink x {sp(a[:,j],a[:,17]):.2f} y {sp(a[:,j],a[:,18]):.2f}')
for t in (0,10,20,30): print('finger crosses less than',t,'mm above rim:',[int(i) for i in a[a[:,1]<t,0]],'| ball less than',t,':',[int(i) for i in a[a[:,2]<t,0]])
print('release with finger below rim',int((a[:,5]<0).sum()),'of 50; gripper surface over the wall band and below rim: before release',int((a[:,8]<0).sum()),'after',int((a[:,10]<0).sum()),'after by >10 mm',int((a[:,10]<-10).sum()),'>20',int((a[:,10]<-20).sum()))
wall=[];pen=[];gr=[]; W2=['back(BL-BR)','right(BR-FR)','front(FR-FL)','left(FL-BL)']
for i in range(N):
    if a[i,10]>-4: continue
    k=b[i]+int(round(a[i,11]*30)); s,f,m,_=fk(S[[k]]); p=np.concatenate([f,m],1)[0]; q=rim(st[i,:2]); lowp=p[p[:,2]<RIM-.003]; d,w=sd(lowp[:,:2],q); j=int(np.argmin(d)); wall.append(W2[w[j]]); pen.append(d[j]*1e3); gr.append(S[k,5])
import collections; print('wall at the lowest point after release',collections.Counter(wall)); print('horizontal gap there, mm (negative: through the wall)',np.percentile(pen,[10,50,90]).round(1),'gripper opening',np.percentile(gr,[10,50,90]).round())
J=[]
for j in range(5):
    x=S[[b[i]+int(a[i,0]*0+EV[i]['release']*30) for i in range(N)]].copy(); y=x.copy(); y[:,j]+=1; J.append((fk(y)[0]-fk(x)[0]).mean(0)*1e3)
print('tip mm per degree at release',dict(zip('pan lift elbow wflex wroll'.split(),[np.round(u,1).tolist() for u in J])))
