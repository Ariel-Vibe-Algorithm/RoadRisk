const {createCanvas, loadImage, Path2D} = require('@napi-rs/canvas');
const fs = require('fs');
const {once} = require('events');
process.chdir(__dirname);
const {GlobalFonts}=require('@napi-rs/canvas');
for(const file of fs.readdirSync('fonts'))if(/\.(ttf|otf)$/i.test(file))GlobalFonts.registerFromPath(require('path').resolve('fonts',file));
const E=require('./edit.json'),F=E.fonts,S=E.sizes;
const people=require('./portraits.json').map((p,i)=>({...p,...E.team[i]}));
const W=1920, H=1080, s=2;
const surface=createCanvas(W,H);
let c=surface.getContext('2d');
const ink='#101317', chalk='#fff9df', yellow='#ffda16', red='#ea3823';
const clamp=t=>Math.max(0,Math.min(t,1));
const ease=t=>1-Math.pow(1-clamp(t),3);
const pop=t=>1+2.5*Math.pow(clamp(t)-1,3)+1.5*Math.pow(clamp(t)-1,2);
const mix=(a,b,t)=>a+(b-a)*t;
function local(fn){c.save();fn();c.restore()}
function rect(x,y,w,h,color){c.fillStyle=color;c.fillRect(x,y,w,h)}
function path(p,fill,stroke,width=1){
  const shape=typeof p==='string'?new Path2D(p):p;
  if(fill){c.fillStyle=fill;c.fill(shape)}
  if(stroke){c.strokeStyle=stroke;c.lineWidth=width;c.stroke(shape)}
}
function type(str,x,y,size,color,font=E.fonts.roles,width=null,align='left',outline=0){
  local(()=>{
    c.font='bold '+size+'px "'+font+'"';
    const metrics=c.measureText(str);
    const factor=width?width/metrics.width:1;
    c.translate(x,y); c.scale(factor,1);c.textAlign=align;c.fillStyle=color;
    if(outline){c.strokeStyle=color;c.lineWidth=outline;c.strokeText(str,0,0)}
    c.fillText(str,0,0);
  })
}
function label(str,x,y,size,color,limit,align='left'){
  type(str,x,y,size,color,E.fonts.labels,limit,align);
}
function arrows(x,y,h,color,count=3){
  local(()=>{
    c.translate(x,y);c.scale(h/20,h/20);
    for(let i=0;i<count;i++){
      path('M0 0 H7 L14 10 7 20 H0 L7 10 Z',color);
      c.translate(11,0);
    }
  })
}
function logo(x,y,w,color=ink,accent=red){
  local(()=>{
    c.translate(x,y);c.scale(w/200,w/200);c.transform(1,0,-.15,1,0,0);
    type(E.brand.first,0,34,40,color,E.fonts.display,81,'left',1);
    type(E.brand.last,83,34,40,accent,E.fonts.display,69,'left',1);
    arrows(158,4,30,accent,2);
  })
}
function randGen(seed){
  return ()=>{seed=(seed*1664525+1013904223)>>>0;return seed/4294967296}
}
function layer(w,h,fn){
  const img=createCanvas(w,h), prev=c;c=img.getContext('2d');
  fn();c=prev;return img;
}
function filename(i,frame){
  return 'frames/'+i+'-'+String(frame).padStart(3,'0')+'.jpg'
}
const jokes=people.map(p=>p.bubble), tasks=people.map(p=>p.tasks);
const print=layer(W,H,()=>{
  const rand=randGen(321);
  for(let i=0;i<90000;i++)rect(rand()*W,rand()*H,rand()*3,.5+rand()*2,i%2?'#fff8df1d':'#090a1824');
});
const dots=layer(W,H,()=>{
  c.scale(2,2);c.fillStyle='#080b154c';
  for(let y=0;y<140;y++)for(let x=0;x<242;x++){
    const radius=.25+1.45*Math.pow(Math.sin(x*.023+y*.022),4);
    c.beginPath();c.arc(x*4+(y%2)*2,y*4,radius,0,Math.PI*2);c.fill();
  }
});
function hebrew(text,x,y,size,color,width){
  local(()=>{
    c.direction='rtl';
    type(text,x,y,size,color,E.fonts.hebrew,width,'center');
  })
}
function opening(f){
  rect(0,0,960,540,'#fff');
  rect(0,0,960,11,'#203a63');
  rect(0,502,960,38,'#e5ebf3');
  label(E.brand.name,48,527,16,'#34506d');
  label(E.opening.school,907,527,16,'#34506d',null,'right');
  hebrew(E.opening.heading,481,202,S.heading,'#1e3967',E.widths.heading);
  rect(174,232,612,2,'#aabcd2');
  const line=E.opening.typing;
  const keyframes=[8,11,14,17,20,26,31,34,38,42,46,50,53,56,60,64,67,70,72,75,81,87];
  const chars=line.slice(0,Math.round(line.length*keyframes.filter(t=>f>=t).length/keyframes.length));
  local(()=>{
    c.direction='rtl';c.font=`bold ${S.typing}px "${F.hebrew}"`;c.textAlign='right';
    c.fillStyle='#444755'; c.fillText(chars,650,297);
    if(f<77 || (f>=84 && f<95))rect(645-c.measureText(chars).width,266,2,39,ink);
  });
  if(f<84)return;
  const hover=f>=110,press=f>=118;
  local(()=>{
    c.translate(730,424);const z=pop((f-84)/8)*(press?.92:1);c.scale(z,z);
    rect(-112,-31,224,62,hover?yellow:ink);
    label(E.opening.skip,-90,8,S.skip,hover?ink:'white');
    arrows(66,-12,24,hover?ink:yellow,2);
  });
  const slide=smooth((f-90)/23);
  local(()=>{
    c.translate(mix(361,768,slide),mix(353,434,slide)-Math.sin(slide*Math.PI)*50-13*Math.sin(pi*clamp((f-85)/7)));
    if(press)c.scale(.83,.83);
    path('M0 0 L4 48 16 37 26 56 35 51 25 33 42 31 Z',ink,'white',3);
  });
}
function road(f,y,rot){
  local(()=>{
    c.translate(480,y);c.rotate(rot);
    rect(-760,-55,1520,110,ink);rect(-760,-48,1520,3,chalk);rect(-760,45,1520,3,chalk);
    for(let x=-800+f*8%83;x<800;x+=83)rect(x,-3,44,6,yellow);
  })
}
function openingLogo(f){
  rect(0,0,960,540,yellow);c.drawImage(dots,0,0,960,540);
  road(f,257,-.44);road(f,302,.42);
  local(()=>{
    c.translate(480,270);c.rotate(-.065);
    const k=pop((f+1)/8)+.004*f;c.scale(k,k);
    rect(-540,-104,1080,208,ink);
    logo(-331,-66,618,chalk,yellow);
    rect(257,-46,78,81,red);type(E.brand.suffix,295,19,69,chalk,E.fonts.display,44,'center');
  });
  c.drawImage(print,0,0,960,540);
}
function burst(cx,cy,i){
  local(()=>{
    const r=randGen(33+i);c.translate(cx,cy);
    for(let a=0;a<88;a++){
      c.rotate(r()*.06+.043);
      const width=1+r()*12;
      path('M'+(172+r()*255)+' 0 L1160 '+width+' V-'+width+' Z',a%8===0?red:ink);
    }
  });
}
function portrait(p,cx,cy,z,border=7){
  local(()=>{
    c.translate(cx,cy);c.scale(z,z);c.translate(-p.center[0],-p.center[1]);
    c.lineJoin='round';
    local(()=>{c.translate(6/z,6/z);path(p.outline,ink,ink,(2*border+5)/z)});
    path(p.outline,ink,yellow,border*2/z);
    c.clip(p.outline);
    c.drawImage(p.portrait,0,0,450,800);
  })
}
function badge(x,y){
  local(()=>{
    c.translate(x,y);c.transform(1,0,-.12,1,0,0);
    rect(-4,-5,166,35,ink);
    logo(6,-1,123,chalk,yellow);
    label(E.brand.suffix,135,20,19,chalk);
  });
}
function live(i,f,pic){
  const p=people[i],left=i%2===1;
  const tx=left?712:245;
  rect(0,0,960,540,ink);
  local(()=>{
    c.translate(tx,270);c.rotate(-.083);c.transform(1,0,-.08,1,0,0);
    for(let j=-3;j<=3;j++){
      const x=(j%2?1:-1)*(f-30)*.85;
      const y=47+j*142;
      if(j===0)type(p.role,x,y,S.roleTitle,yellow,E.fonts.display,380,'center',2);
      else{
        c.save();c.translate(x,y);c.font=`bold ${S.roleTitle}px "${F.display}"`;c.textAlign='center';
        c.scale(380/c.measureText(p.role).width,1);c.strokeStyle='#656867';c.lineWidth=1.8;c.strokeText(p.role,0,0);c.restore();
      }
    }
  });
  const dx=left?0:960;
  local(()=>{
    const edge=left?'M0 0 H531 L435 540 H0 Z':'M960 0 H525 L429 540 H960 Z';
    c.clip(new Path2D(edge));
    const w=535+f*1.2;
    const top=[333,343,363,323][i];
    const end=[330,269,301,305][i];
    const anchor=mix(top,end,ease((f-34)/25));
    c.drawImage(pic,left?0:dx-w,250-anchor*w/450,w,w*800/450);
  });
  path(left?'M531 0 L435 540':'M525 0 L429 540',null,yellow,9);
  badge(tx-75,43);
  local(()=>{
    c.translate(tx-86,453);
    for(let j=0;j<8;j++) {
      c.globalAlpha=(Math.floor(f/3)+j)%8<3?1:.25;
      arrows(j*22,0,32,chalk,1)
    }
  });
  c.drawImage(print,0,0,960,540);
}
function freeze(i,f){
  const p=people[i], left=i%2===1;
  const cx=[775,193,747,158][i], cy=[235,229,213,218][i], tx=left?668:286;
  rect(0,0,960,540,'#f5efdb');c.drawImage(dots,0,0,960,540);
  burst(cx,cy,i);
  road(f,418,left?.265:-.265);
  const z=[1.68,1.58,1.88,1.94][i]*(1+f*.00085+.09*Math.exp(-f/3));
  portrait(p,cx,cy,z,7);
  local(()=>{
    c.translate(tx+(left?1:-1)*610*(1-ease(f/6)),252);
    c.rotate(-.055);
    const [first,...rest]=p.name.trim().split(/\s+/); const last=rest.join(' ');
    badge(-217,-194);
    local(()=>{
      c.transform(1,0,-.085,1,0,0);
      rect(-220,-149,455,113,ink);
      type(first,-205,-55,S.first,chalk,E.fonts.display,first.length===3?192:254,'left',2);
      arrows(132,-115,49,yellow,3);
      rect(-222,-37,469,141,ink);rect(-229,-44,469,141,yellow);
      type(last,-212,75,S.last,ink,E.fonts.display,429,'left',2.5);
    });
    local(()=>{
      c.translate(-14,99);const b=pop((f-3)/6);
      c.scale(b,b);const width=[145,173,138,212][i];
      rect(-211,0,width,56,red);
      type(p.role,-201,44,S.badge,'white',E.fonts.roles,width-20,'left',.8);
    });
  });
  local(()=>{
    const bx=left?678:283;
    c.translate(bx,461);c.rotate(.019);
    const h=pop((f-2)/5);
    c.scale(h,h);
    const w=E.widths.bubbles[i];
    const dir=left?-1:1;
    local(()=>{
      c.scale(dir,1);
      const box=new Path2D();box.roundRect(-w/2,-36,w,72,16);
      box.moveTo(w/2-2,-21);box.lineTo(w/2+53,-28);box.lineTo(w/2-1,9);
      path(box,'white',ink,4);
      path('M'+(w/2-9)+' -16 L'+(w/2+39)+' -23 L'+(w/2-6)+' 9 Z','white');
    });
    hebrew(jokes[i],0,10,S.bubble,ink,w-44);
  });
  c.drawImage(print,0,0,960,540);
}
function team(f){
  rect(0,0,960,540,ink);
  local(()=>{
    logo(358,12,231,chalk,yellow);
    rect(574,17,34,33,red);type(E.brand.suffix,591,43,29,chalk,E.fonts.display,18,'center');
    for(let k=0;k<2;k++){
      const offset=k?641:30;
      rect(offset,32,289,2,'#767670');
      for(let j=0;j<6;j++)rect(offset+j*51,30,33,6,yellow);
    }
  });
  for(const [i,p] of people.entries()){
    const t=f-i*7;
    if(t<0)continue;
    local(()=>{
      c.translate(i*240,480*(1-ease((t+1)/7)));
      const panel=new Path2D('M'+(i===0?0:18)+' 67 H'+(i===3?240:253)+' L'+(i===3?240:229)+' 345 H'+(i===0?0:-6)+' Z');
      local(()=>{
        c.clip(panel);
        rect(-22,65,295,288,i%2?'#f2eddf':yellow);
        c.drawImage(dots,-200-i*145,-38,960,540);
        const z=[.93,.95,1.07,1.29][i]*(1+.09*(1-ease(t/9)));
        portrait(p,[128,112,123,107][i],200,z,3);
        c.drawImage(print,-i*240,0,960,540);
      });
      if(i>0)rect(0,358,1.5,146,'#494b4b');
      type(p.name,120,389,S.teamName,chalk,E.fonts.roles,199,'center',.6);
      local(()=>{
        c.translate(120,415);c.transform(1,0,-.12,1,0,0);
        const w=[89,108,83,121][i];
        rect(-w/2,-16,w,33,yellow);
        type(p.role,0,10,S.teamRole,ink,E.fonts.roles,w-22,'center',.4);
      });
      for(const [j,line] of tasks[i].entries()){
        label(line,120,465+j*26,S.task,'#f4f3eb',null,'center');
      }
    });
  }
}
function transition(delta){
  if(delta < -4||delta>3)return;
  local(()=>{
    c.translate(480+delta*212,270);c.rotate(.24);
    rect(-232,-540,425,1080,ink);
    rect(-183,-540,339,1080,yellow);
    rect(-213,-540,10,1080,yellow);
    c.setLineDash([50,29]);path('M-5 -520 V510',null,ink,9);
  })
}
const pi=Math.PI, white='#fffaf1', skin='#ffba80', deep='#24364c', shade='#111a2b', trim='#b3c7d1';
function smooth(x){const v=clamp(x);return v*v*(3-2*v)}
function disc(x,y,r,col,edge,lw=4){
 const cir=new Path2D();cir.arc(x,y,r,0,2*pi);path(cir,col,edge,lw)
}
function rounded(x,y,w,h,r,col,edge,lw=4){
 const box=new Path2D();box.roundRect(x,y,w,h,r);path(box,col,edge,lw)
}
function mapLayer(t){
 const roadX=(7.14-t)*(178-99*smooth((t-6.18)/1.63));
 c.translate(roadX,0);
 rect(-2400,-1800,4800,3600,'#1e272c');
 const rng=randGen(843);
 for(let i=0;i<225;i++){
   const x=rng()*2500-1650,y=rng()*1600-800;
   local(()=>{c.translate(x,y);c.rotate(-.42);rounded(0,0,28+rng()*68,14+rng()*32,7,i%3?'#273137':'#233a35')});
 }
 for(let j=-6;j<=5;j++){
   const y=j*112+61;
   path('M-1700 '+y+' l600 -102 262 80 520 -47 682 85',null,'#3a464a',5);
 }
 for(let j=-7;j<=5;j++){
   const x=j*171-120;
   path('M'+x+' -1000 l-72 640 108 370 -158 900',null,'#374349',6);
 }
 const route='M-2100 0 H177 Q208 0 240 -31 L875 -730';
 const cross='M-355 -992 L170 -6 227 166 697 896';
 const fork='M-1300 647 L-244 387 -99 218 128 66 176 0';
 function highway(line,w,color){path(line,null,'#182024',w+6);path(line,null,color,w)}
 highway(cross,13,'#c89150');highway(fork,10,'#ba8548');highway(route,19,'#dca059');
 const hazard='M0 0 H175 Q210 0 241 -33 L333 -133';
 const branch='M105 -130 L176 -1 207 92';
 c.lineCap='round';
 for(const line of [hazard,branch]){
  for(const [w,col] of [[101,'#eb3d431c'],[76,'#ff454530'],[46,'#ff293326'],[22,'#f04b49'],[14,'#ff6258']])path(line,null,col,w);
 }
 local(()=>{
  c.translate(115,-181);c.rotate(1.33);
  rounded(-21,-15,42,30,6,'#2b6bad',white,2.5);label(E.map.road,0,8,21,white,null,'center');
 });
}
function notifyDriver(f){
 local(()=>{
  c.translate(480,86-190*(1-ease((f+1)/8)));
  c.shadowColor='#00000090';c.shadowBlur=30;c.shadowOffsetY=9;
  rounded(-319,-61,638,122,27,'#fffafa',null);c.shadowBlur=0;c.shadowOffsetY=0;
  rounded(-319,-61,638,122,27,null,'#fb3b40',4.5);
  rounded(216,-37,76,76,19,'#e52f34');
  path('M254 -24 L281 22 H227Z',white,white,4);
  rounded(251,-12,6,18,3,red);disc(254,14,3.4,red);
  label(E.brand.name,197,-26,16,'#a02025',null,'right');
  hebrew(E.map.time,-259,-28,15,'#6d6b6b',45);
  c.direction='rtl';c.textAlign='right';c.fillStyle=ink;
  c.font=`bold ${S.alert}px "${F.hebrew}"`;c.fillText(E.map.alert,197,8);
  c.font=`${S.action}px "${F.hebrew}"`;c.fillText(E.map.action,197,40);
 });
}
let interior,footwell,trainer,aerial,land,car,footCut,sideView;
async function loadPhotography(){
 const dir='generated_images/';
 const photo=prefix=>loadImage(dir+fs.readdirSync(dir).find(n=>n.startsWith('exec-'+prefix)));
 [interior,footwell,trainer,aerial]=await Promise.all(['3ce','66','50c','5d5'].map(photo));
 footCut=layer(1024,1536,()=>{
   c.drawImage(trainer,0,0);
   const pixels=c.getImageData(0,0,1024,1536),d=pixels.data;
   for(let k=0;k<d.length;k+=4){
     const spill=d[k+1]-Math.max(d[k],d[k+2]);
     d[k+3]=Math.round(255*clamp((72-spill)/65));
     if(spill>0)d[k+1]=Math.max(d[k],d[k+2]);
     d[k]*=.71;d[k+1]*=.73;d[k+2]*=.78;
   }
   c.putImageData(pixels,0,0);
 });
 car=layer(1440,810,()=>{
   c.scale(2,2);
   c.clip(new Path2D('M305 136 L305 95 Q307 49 360 49 Q418 48 417 102 L417 138 Q428 143 428 154 L418 150 418 289 Q416 343 390 345 L330 345 Q303 344 304 290 L304 150 294 154 Q294 143 305 136Z'));
   c.drawImage(aerial,0,0,720,405);
 });
 land=layer(1440,810,()=>{
   c.scale(2,2);c.drawImage(aerial,0,0,720,405);
   c.drawImage(aerial,448/720*aerial.width,0,26/720*aerial.width,aerial.height,284,0,166,405);
 });
 sideView=layer(1440,810,()=>{
   c.scale(2,2);c.drawImage(interior,0,0,720,405);
   c.drawImage(interior,65/720*interior.width,0,18/720*interior.width,34/405*interior.height,100,0,148,43);
 });
}
function inside(f){
 const t=f/30;
 const beat=(t-.016)/.44117647*2*pi;
 const bend=.5-.5*Math.cos(beat);
 const delta=.052*Math.sin(beat-.2)+.015*Math.sin(beat*.5);
 local(()=>{
  c.scale(4/3,4/3);
  const zoom=1.065+.024*Math.sin(t*1.2)-.026*smooth((f-77)/22);
  c.translate(359+Math.sin(t*2)*2,202.5+Math.sin(t*12)*.53);c.scale(zoom,zoom);c.translate(-360,-202.5);
  c.drawImage(sideView,0,0,720,405);
  local(()=>{
   c.clip(new Path2D('M97 39 Q283 36 383 56 Q502 72 582 121 L658 171 Q556 151 577 232 L599 245 257 245 120 198 Z'));
   for(const [y,h,speed] of [[38,175,120],[213,34,475]]){
     const w=407;
     for(let i=-1;i<4;i++){
       local(()=>{
        c.translate(96+i*w-(speed*t)%(2*w),0);
        if(i%2){c.translate(w,0);c.scale(-1,1)}
        c.drawImage(interior,286/720*interior.width,(y===38?101:y)/405*interior.height,276/720*interior.width,(y===38?112:h)/405*interior.height,0,y,w+.5,h+.6)
       })
     }
   }
  });
  local(()=>{
   c.translate(163+3.6*bend,192+2*bend);c.rotate(delta);c.translate(-163,-192);
   c.clip(new Path2D('M110 166 L88 143 Q66 121 80 83 Q92 43 131 36 Q180 11 219 27 Q235 25 248 47 L246 64 238 65 L257 95 266 101 268 113 281 126 279 133 269 137 269 147 271 154 269 164 275 180 Q277 196 244 197 L234 201 228 226 219 263 Q157 240 130 232 L135 203 Q113 197 110 166Z'));
   c.drawImage(interior,0,0,720,405);
  });
  local(()=>{
   c.clip(new Path2D('M78 265 Q103 236 132 233 L220 263 231 222 252 245 269 252 256 287 83 291Z'));
   c.drawImage(interior,0,0,720,405);
  });
  c.globalAlpha=.045*(1+Math.sin(t*7.3));
  rect(0,0,720,405,'#ffc172');
 });
}
function overhead(f){
 const seconds=f/30;
 const rise=smooth((f-95)/76), angle=-pi/2+rise*.275;
 const cx=480-64*rise,cy=270+88*rise,scale=1.55*Math.pow(.184,rise);
 local(()=>{
   c.translate(cx,cy);c.rotate(angle);
   const z=1+3.75*(1-rise);c.scale(z,z);
   mapLayer(seconds+.42);
 });
 if(f<160)local(()=>{
   c.globalAlpha=1-smooth((f-123)/33);
   c.translate(cx,cy);c.rotate(angle+pi/2);c.scale(scale,scale);
   const pos=(seconds*1004)%810;
   for(let j=-6;j<6;j++)local(()=>{
     c.translate(-360,405*j+pos);
     if(j%2){c.translate(0,405);c.scale(1,-1)}
     
    c.drawImage(land,0,-.6,720,406.2);
    for(const side of [-1,1])local(()=>{
      c.translate(side<0?0:720,0); c.scale(side,1);
      for(let a=0;a<5;a++)local(()=>{
        c.translate(204*a,0);
        if(!(a%2)){c.translate(204,0);c.scale(-1,1)}
        c.drawImage(land,side<0?0:1040,0,400*(side<0?.55:1),810,-.7,-.6,205.4,406.2);
      });
    });
   });
 });
 local(()=>{
   c.translate(cx,cy);c.rotate(angle+pi/2);c.scale(scale,scale);
   c.shadowColor='#000b';c.shadowOffsetX=12*scale;c.shadowOffsetY=13*scale;c.shadowBlur=13*scale;
   c.drawImage(car,-360,-197,720,405);
 });
 if(f<113)local(()=>{
    c.globalAlpha=1-smooth((f-100)/13);
    inside(f)
 });
 if(f>=199)notifyDriver(f-199);
}
function releasePedal(f){
 const unload=smooth((f-12)/38),move=smooth((f-40)/53),rest=smooth((f-81)/22);
 const lift=unload*(1-rest);
 local(()=>{
  c.scale(4/3,4/3);
  c.translate(360,202.5);
  const z=1.06-.055*smooth(f/98);
  c.scale(z,z);c.translate(-360,-202.5);
  c.drawImage(footwell,0,0,720,405);
  if(unload<1){
    rect(513,52,68,185,'#07080b');
    c.drawImage(footwell,510/720*footwell.width,48/405*footwell.height,74/720*footwell.width,194/405*footwell.height,510,48,74,194-19*(1-unload));
  }
  const x=546-182*move-5*unload, y=83-21*unload+89*move+33*rest;
  local(()=>{
   c.translate(x,y);c.rotate(.035-.125*move-.045*Math.sin(move*pi));
   const w=266+24*lift,h=389+22*lift-39*rest;
   c.shadowColor='rgba(0,0,0,.94)';c.shadowBlur=19+26*lift;c.shadowOffsetX=9+14*lift;c.shadowOffsetY=6+24*lift;
   c.drawImage(footCut,-w*.484,-h*.015,w,h);
  });
  const g=c.createLinearGradient(0,110,0,412);g.addColorStop(0,'rgba(0,0,0,0)');g.addColorStop(1,'#02081073');
  rect(0,110,720,302,g);
 });
}
function close(f){
 local(()=>{
   const v=smooth(f/17);
   c.translate(0,566*(1-v));
   rect(0,-10,960,560,'#fff');rect(0,-10,960,10,yellow);
   c.globalAlpha=ease((f-10)/13);
   const ty=12*(1-ease((f-10)/18));
   c.translate(0,ty);
   rect(103,279,407*ease((f-15)/17),16,yellow);
   hebrew(E.end,480,283,S.end,ink,E.widths.end);
   logo(390,360,185,ink,'#e33327');
 });
}
async function draw(frame){
  if(frame<121 || frame>=497){
    c.save(); c.scale(2,2); c.lineJoin="round";
    if(frame<121) opening(frame);
    else if(frame<597) inside(frame-497);
    else if(frame<756) overhead(frame-497);
    else {
      releasePedal(Math.min(frame-756,119));
      if(frame>=889)close(Math.min(frame-889,37));
    }
    c.restore();return;
  }
  const n=Math.min(frame-69,376);
  c.save();c.scale(s,s);c.lineJoin='round';
  const entries=[79,145,211,278];
  if(n<79)openingLogo(n-52);
  else if(n>=344)team(n-344);
  else {
    const i=entries.findLastIndex(cut=>n>=cut);
    const f=n-entries[i],p=people[i];
    if(f<26){
      const a=f/25;
      const frame=Math.round(mix([8,45,34,44][i],p.freeze,a));
      live(i,59*a,await loadImage(filename(i,frame)));
    }else{
      freeze(i,f-26);
      if(f<28){c.globalAlpha=[.61,.18][f-26];rect(0,0,960,540,chalk)}
    }
  }
  for(const cut of [...entries,344])transition((n-cut)*1.65);
  c.restore();
}
async function main(){
  await loadPhotography();
  for(const [i,p] of people.entries()){
    const im=await loadImage(filename(i,p.freeze));p.outline=new Path2D(p.mask);
    p.portrait=layer(1080,1920,()=>{
      c.filter='contrast(1.15) saturate(1.07) brightness(1.055)';
      c.imageSmoothingQuality='high';c.drawImage(im,0,0,1080,1920);
    });
  }
  const picks=[95,136,165,201,232,265,296,331,364,399,460,540,632,676,726,810,940];
  if(process.argv[2]==='render'){
    const ff=require('child_process').spawn('ffmpeg',['-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgba','-s','1920x1080','-r','30','-i','pipe:0','-i','mix-v8.m4a','-map','0:v','-map','1:a','-c:a','copy','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-threads','6','-crf','15','-preset','veryfast','-movflags','+faststart','RoadRisk-edit.mp4'],{stdio:['pipe','inherit','inherit']});
    const done=once(ff,'close');
    for(let n=0;n<1007;n++){
      await draw(n);
      if(!ff.stdin.write(Buffer.from(surface.data())))await once(ff.stdin,'drain');
      if(n%100===0)console.error(n+'/1007');
    }
    ff.stdin.end(); if((await done)[0]!==0)throw Error('FFmpeg failed');
  }else{
    fs.mkdirSync('preview',{recursive:true});
    const single=process.argv[2]==='frame';
    const sheet=createCanvas(1440,1620),ctx=sheet.getContext('2d');
    ctx.fillStyle=ink;ctx.fillRect(0,0,1440,1620);
    for(const [i,n] of (single?[Number(process.argv[3])]:picks).entries()){
      if(!Number.isInteger(n)||n<0||n>1006)throw Error('frame 0..1006');
      await draw(n);
      fs.writeFileSync('preview/'+String(n).padStart(4,'0')+'.jpg',surface.toBuffer('image/jpeg',94));
      ctx.drawImage(await loadImage(surface.toBuffer('image/png')),(i%3)*480,Math.floor(i/3)*270,480,270);
    }
    if(!single)fs.writeFileSync('preview/index.jpg',sheet.toBuffer('image/jpeg',95));
  }
}
main().catch(e=>{console.error(e);process.exit(1)});
