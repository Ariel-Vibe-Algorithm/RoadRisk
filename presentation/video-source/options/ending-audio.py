# סאונד הסיום: המיקס המקורי + סוויש על השורה הראשונה + פופ על השנייה
import numpy as np,subprocess,wave,os
sr=48000;rng=np.random.default_rng(11);H=os.path.dirname(os.path.abspath(__file__))
x=np.frombuffer(subprocess.run(['ffmpeg','-loglevel','error','-i',H+'/../mix-v8.m4a','-ac','2','-ar',str(sr),'-f','f32le','-'],capture_output=True).stdout,np.float32).reshape(-1,2).astype(float)
def band(n,fc,q):
    out=np.zeros(n);L=2048;w=np.hanning(L)
    for a in range(-L//2,n,L//2):
        c=fc((a+L/2)/n);y=np.fft.rfft(rng.standard_normal(L*2));f=np.fft.rfftfreq(L*2,1/sr);g=np.fft.irfft(y*np.exp(-.5*(np.log2(np.maximum(f,1)/c)/q)**2),L*2)[L//2:L//2+L]*w
        i,j=max(0,a),min(n,a+L)
        if j>i:out[i:j]+=g[i-a:j-a]
    return out/np.abs(out).max()
n=int(.42*sr);u=np.arange(n)/n;env=np.sin(np.pi*u**.8)**2.2
sw=np.stack([band(n,lambda v:700*(3.2**np.sin(np.pi*min(1,max(0,v)))),.55) for _ in(0,1)],1);sw=(.7*sw.mean(1,keepdims=True)+.3*sw)*env[:,None];sw*=.32/np.abs(sw).max()
m=int(.11*sr);t=np.arange(m)/sr;f=330+620*(1-np.exp(-t*55));pop=np.sin(2*np.pi*np.cumsum(f)/sr)*np.exp(-t*42)*np.minimum(1,t/.002);pop+=.18*np.sin(4*np.pi*np.cumsum(f)/sr)*np.exp(-t*70);pop*=np.linspace(1,0,m)**.5;pop*=.30/np.abs(pop).max()
A,Z=756/30,1007/30;N=int(round((Z-A)*sr));bed=np.zeros((N,2));s=x[int(A*sr):int(A*sr)+N];bed[:len(s)]=s
def put(fr,y):
    a=int((fr-756)/30*sr);y=y if y.ndim==2 else y[:,None];bed[a:a+len(y)]+=y
put(889+13,sw);put(889+46,pop)
db=lambda y:round(float(20*np.log10(np.sqrt((y**2).mean())+1e-9)),1)
print('swoosh',db(sw),'pop',db(pop),'music around it',db(bed[int(4.0*sr):int(4.6*sr)]),'peak',round(float(np.abs(bed).max()),2))
w=wave.open(H+'/V/end.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(sr);w.writeframes((np.clip(bed,-1,1)*32767).astype('<i2').tobytes());w.close()
