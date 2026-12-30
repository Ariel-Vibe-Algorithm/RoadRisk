# פס הקול המלא: גרסה 8 + משפט חצוצרות נוסף (8 פעימות) + סוויש ופופ בסיום
import numpy as np,subprocess,wave,os,re
H=os.path.dirname(os.path.abspath(__file__));sr=48000;B=.44118
src=open(H+'/ending-audio.py',encoding='utf8').read().split("A,Z=756/30")[0].replace("os.path.dirname(os.path.abspath(__file__))","H")
ns={'H':H};exec(src.replace("H=H",""),ns);x,sw,pop=ns['x'],ns['sw'],ns['pop']
p=int(round((148/30+7*B)*sr))-int(.012*sr);L=169412;X=int(.012*sr);r=np.linspace(0,np.pi/2,X)[:,None]
y=np.concatenate([x[:p-X],x[p-X:p]*np.cos(r)+x[p-X-L:p-L]*np.sin(r),x[p-L:]])
N=int(round(1113/30*sr));o=np.zeros((N,2));o[:min(N,len(y))]=y[:N]
for fr,s in((889+106+13,sw),(889+106+46,pop)):
    a=int(fr/30*sr);s=s if s.ndim==2 else s[:,None];o[a:a+len(s)]+=s
print('len',N/sr,'peak',round(float(np.abs(o).max()),2),'loop sec',L/sr)
w=wave.open(H+'/V/full.wav','wb');w.setnchannels(2);w.setsampwidth(2);w.setframerate(sr);w.writeframes((np.clip(o,-1,1)*32767).astype('<i2').tobytes());w.close()
