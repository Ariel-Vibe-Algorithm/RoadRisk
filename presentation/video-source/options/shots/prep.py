# מתאים את קליפי Kling (24fps) לתזמון הסרטון (30fps) עם אינטרפולציית תנועה
import cv2,numpy as np,os,sys
from scipy.interpolate import PchipInterpolator as P
def load(f):
    c=cv2.VideoCapture(f);o=[]
    while True:
        ok,x=c.read()
        if not ok:return o
        o.append(x)
dis=cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
def flow(a,b,s):
    g=[cv2.cvtColor(cv2.resize(i,None,fx=s,fy=s,interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2GRAY) for i in(a,b)]
    f=dis.calc(g[0],g[1],None);h,w=a.shape[:2];return cv2.resize(f,(w,h))/s
def interp(fr,t,s,cache):
    t=min(max(t,0),len(fr)-1);i=int(t);k=t-i
    if k<.06 or i+1>=len(fr):return fr[i]
    if k>.94:return fr[i+1]
    if i not in cache:cache.clear();cache[i]=(flow(fr[i],fr[i+1],s),flow(fr[i+1],fr[i],s))
    fa,fb=cache[i];h,w=fr[0].shape[:2];X,Y=np.meshgrid(np.arange(w,dtype=np.float32),np.arange(h,dtype=np.float32))
    a=cv2.remap(fr[i],X-fa[...,0]*k,Y-fa[...,1]*k,cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    b=cv2.remap(fr[i+1],X-fb[...,0]*(1-k),Y-fb[...,1]*(1-k),cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
    return cv2.addWeighted(a,1-k,b,k,0)
os.makedirs('d',exist_ok=True);os.makedirs('p',exist_ok=True)
# נהג: שיא ההנהון על פעימות 1,3,5,7
B=.44118;fr=load('driver.mp4')
m=P([0,B,3*B,5*B,7*B,9*B],[.671-.95*B,.671,1.483,2.267,3.12,3.842]);c={}
for n in range(116):cv2.imwrite(f'd/{n:03d}.jpg',interp(fr,float(m(n/30))*24,.5,c),[1,95])
print('driver src range',float(m(0)),float(m(115/30)))
# דוושה: לחיצה, שחרור, נסיגה, ואז רגל נחה עד הסוף
fr=load('pedal.mp4');sd=np.stack([cv2.cvtColor(f[330:520,960:1110],cv2.COLOR_BGR2GRAY) for f in fr[::6]]).astype(float).std(0).mean();print('accelerator region temporal std',round(sd,2))
m=P([0,.7,1.3,2.9,3.2,5.1],[1.35,2.0,2.42,3.55,3.75,5.0]);c={}
for n in range(152):
    x=interp(fr,float(m(n/30))*24,.75,c);cv2.imwrite(f'p/{n:03d}.png',x,[cv2.IMWRITE_PNG_COMPRESSION,1])
