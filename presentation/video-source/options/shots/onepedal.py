# משאיר דוושה אחת בפריים: מוחק את הדוושה הצרה שמימין, שהרגל לא נוגעת בה
import cv2,numpy as np,glob
poly=np.array([(1101,312),(1066,340),(1032,382),(992,436),(964,484),(963,506),(976,515),(1024,518),(1046,502),(1066,462),(1082,415),(1097,360)],np.int32)
M=np.zeros((720,1280),np.uint8);cv2.fillPoly(M,[poly],255);M=cv2.dilate(M,np.ones((3,3)));
edge=np.zeros((720,1280),np.uint8);cv2.fillPoly(edge,[np.array([(1104,300),(1099,345),(1084,420),(1068,470),(1048,515),(1030,545),(1280,545),(1280,300)],np.int32)],255)
M[edge>0]=0
rows=[(y,np.where(M[y])[0]) for y in range(720) if M[y].any()]
soft=cv2.GaussianBlur(M,(0,0),1.6).astype(np.float32)[...,None]/255
rng=np.random.default_rng(2);noise=cv2.GaussianBlur(rng.normal(0,1,(720,1280)).astype(np.float32),(0,0),.9);noise/=noise.std()
for p in sorted(glob.glob('p/*.png')):
    f=cv2.imread(p).astype(np.float32);g=cv2.GaussianBlur(f,(0,0),1.2);L=np.zeros((720,3),np.float32)
    for y,xs in rows:L[y]=g[y,xs[0]-16:xs[0]-5].mean(0)
    ys=[y for y,_ in rows];S=L[ys];S=cv2.GaussianBlur(S[:,None,:],(1,0),sigmaX=.1,sigmaY=5)[:,0] if False else np.stack([np.convolve(np.pad(S[:,c],10,'edge'),np.hanning(21)/np.hanning(21).sum(),'valid') for c in range(3)],1)
    fill=f.copy()
    for (y,xs),col in zip(rows,S):
        fall=np.linspace(1,.72,len(xs))[:,None];fill[y,xs]=col*fall+noise[y,xs][:,None]*1.6
    out=f*(1-soft)+cv2.GaussianBlur(fill,(0,0),.8)*soft
    out=cv2.resize(np.clip(out,0,255).astype(np.uint8),(1920,1080),interpolation=cv2.INTER_LANCZOS4)
    out=cv2.addWeighted(out,1.35,cv2.GaussianBlur(out,(0,0),2.2),-.35,0)
    cv2.imwrite(p.replace('.png','.jpg'),out,[1,94])
