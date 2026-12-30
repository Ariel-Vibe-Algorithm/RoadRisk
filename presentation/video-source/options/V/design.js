// חלופה C: לוחית רישוי. הבדיחה היא הכותרת, השם על לוחית צהובה עם פס IL
const NAMEF='Barlow Condensed',NW='bold ';
function plate(str,x,y,h,o={}){ // x,y פינה שמאלית עליונה. מחזיר רוחב
  const size=h*.92,r=h*.14,band=h*.44;
  let tw;local(()=>{c.font='bold '+size+'px "'+NAMEF+'"';c.letterSpacing=size*.02+'px';tw=c.measureText(str).width});
  const w=band+tw+h*.42,left=o.align==='center'?x-w/2:o.align==='right'?x-w:x;
  if(o.dry)return {w,left};
  local(()=>{
    c.translate(left,y);
    if(o.shadow)rounded(o.shadow,o.shadow,w,h,r,ink,ink,h*.07);
    rounded(0,0,w,h,r,yellow,ink,h*.07);
    local(()=>{const cl=new Path2D();cl.roundRect(h*.035,h*.035,w-h*.07,h-h*.07,r*.8);c.clip(cl);rect(0,0,band,h,'#1f5fae')});
    T('IL',band/2+h*.01,h*.86,h*.32,'#fff','InterB',{align:'center'});
    c.font='bold '+size+'px "'+NAMEF+'"';c.letterSpacing=size*.02+'px';
    const cap=c.measureText('H').actualBoundingBoxAscent;
    c.fillStyle=ink;c.fillText(str,band+h*.2,h/2+cap/2);
  });
  return {w,left};
}
function livePhoto(i,f,pic,left){
  const dx=left?0:960;
  local(()=>{
    c.clip(new Path2D(left?'M0 0 H531 L435 540 H0 Z':'M960 0 H525 L429 540 H960 Z'));
    const w=535+f*1.2,anchor=mix([333,343,363,323][i],[330,269,301,305][i],ease((f-34)/25));
    c.drawImage(pic,left?0:dx-w,250-anchor*w/450,w,w*800/450);
  });
  path(left?'M531 0 L435 540':'M525 0 L429 540',null,yellow,9);
}
live=function(i,f,pic){
  const p=people[i],left=i%2===1,tx=left?724:234;
  rect(0,0,960,540,ink);
  local(()=>{
    c.translate(tx,270);c.rotate(-.083);
    for(let j=-3;j<=3;j++){
      if(!j)continue;
      const x=(j%2?1:-1)*(f-30)*.85;
      local(()=>{c.font='bold 130px "'+NAMEF+'"';c.textAlign='center';c.strokeStyle='#4d5153';c.lineWidth=1.8;c.strokeText(p.role,x,46+j*118+(j>0?22:-22))});
    }
    let h=128;const w=plate(p.role,0,0,h,{dry:true}).w;h=Math.min(h,h*396/w);
    plate(p.role,0,-h/2,h,{align:'center'});
  });
  livePhoto(i,f,pic,left);chip(left?742:44,34);c.drawImage(print,0,0,960,540);
};
freeze=function(i,f){
  const p=people[i],left=i%2===1,cx=[775,193,747,158][i],cy=[235,229,213,218][i];
  rect(0,0,960,540,'#f5efdb');c.drawImage(dots,0,0,960,540);burst(cx,cy,i);road(f,418,left?.265:-.265);
  portrait(p,cx,cy,[1.68,1.58,1.88,1.94][i]*(1+f*.00085+.09*Math.exp(-f/3)),7);
  const L=E.team[i].bubbleLines,bx=[290,694,293,690][i];
  speech(bx,[196,188,190,190][i],L,[108,74,90,76][i],'RubikBk',MOUTH[i],{rot:-.03,k:pop((f-2)/5),reach:[.42,.42,.34,.62][i],px:32,py:30,r:26,shadow:9,base:52,lh:[104,76,90,78][i]});
  local(()=>{
    const h=80,w=plate(p.name,0,0,h,{dry:true}).w,xc=[270,700,262,690][i];
    c.translate(xc+(left?1:-1)*610*(1-ease(f/6)),376);c.rotate(-.03);
    const k=pop((f-3)/6);
    plate(p.name,-w/2,0,h,{shadow:7});
    local(()=>{c.translate(-w/2+16,h+3);c.scale(k,k);slab(p.role,0,0,38,NAMEF,red,'#fff',14,8)});
  });
  chip(left?764:44,24);
  c.drawImage(print,0,0,960,540);
};
team=function(f){
  rect(0,0,960,540,ink);
  brandLogo(346,13,226,chalk,yellow);
  for(let k=0;k<2;k++){const o=k?655:30;for(let j=0;j<6;j++)rect(o+j*48,34,31,6,yellow)}
  for(let i=0;i<4;i++){
    const t=f-i*7,pos=3-i,p=people[i];if(t<0)continue;
    local(()=>{
      c.translate(pos*240,480*(1-ease((t+1)/7)));
      const panel=new Path2D('M'+(pos===0?0:18)+' 67 H'+(pos===3?240:253)+' L'+(pos===3?240:229)+' 345 H'+(pos===0?0:-6)+' Z');
      local(()=>{
        c.clip(panel);rect(-22,65,295,288,pos%2?'#f2eddf':yellow);c.drawImage(dots,-200-pos*145,-38,960,540);
        portrait(p,[128,112,123,107][i],200,[.93,.95,1.07,1.29][i]*(1+.09*(1-ease(t/9))),3);
        c.drawImage(print,-pos*240,0,960,540);
      });
      if(pos>0)rect(0,392,1.5,118,'#494b4b');
      let h=46;const w=plate(p.name,0,0,h,{dry:true}).w;h=Math.min(h,h*216/w);
      plate(p.name,120,326,h,{align:'center'});
      T(p.role,120,408,29,yellow,NAMEF,{align:'center'});
      p.tasks.forEach((l,j)=>T(l,120,450+j*37,33,'#fffdf2','HeeboBk',{align:'center',max:222}));
    });
  }
};
close=function(f){closeBase(f,k=>{
  const [a,b]=E.endLines,s1=112,B='RubikBk',w=measure(b,s1,B),cap=capOf(s1,B,'ה'),wa=measure(a,s1,B),r=480+w/2;
  T(a,r,178,s1,ink,B,{align:'right'});
  rect(r+22-(w+44)*k,212,(w+44)*k,cap+56,yellow);
  T(b,r,240+cap,s1,ink,B,{align:'right'});
  brandLogo(369,410,193,ink,'#e33327');
})};

// חמש פעימות לאדם. החיתוכים, האורך והסאונד זהים לגרסה 8
const BEAT=13.235,PLATE=[1,1,1,2].map(k=>k*BEAT),MOVE=[2,2,2,3].map(k=>k*BEAT); // שבע פעימות. לוחית ב-5 ותזוזה ב-6, ואצל נועם לוחית ב-6 ותזוזה ב-7
const LIVEMOUTH=[[700,300],[222,268],[742,196],[190,232]];
live=function(i,f0,pic){
  const f=f0/59*3*BEAT,p=people[i],left=i%2===1,tx=left?724:234;
  rect(0,0,960,540,ink);
  local(()=>{
    c.translate(tx,270);c.rotate(-.083);
    for(let j=-3;j<=3;j++){
      const x=(j%2?1:-1)*(f0-30)*.85;
      local(()=>{c.font='bold 150px "'+NAMEF+'"';c.textAlign='center';c.strokeStyle='#4d5153';c.lineWidth=2;c.strokeText(p.role,x,52+j*138)});
    }
  });
  livePhoto(i,f0,pic,left);chip(left?742:44,34);
  if(f>=BEAT-2){ // ההרמה נכנסת בפעימה 2 ונשארת שתי פעימות
    const L=E.team[i].setupLines;
    const size=Math.min(...L.map(l=>fit(l,92,'RubikBk',330)));
    speech(left?712:248,262,L,size,'RubikBk',LIVEMOUTH[i],{rot:-.03,k:pop((f-BEAT+3)/4),reach:.6,px:34,py:30,r:24,shadow:8,base:0});
  }
  c.drawImage(print,0,0,960,540);
};
const PX=[272,672,262,694],PLY=[392,392,374,262];
function tag(i,w,h){slab(people[i].role,-w/2+16,h-17,38,NAMEF,red,'#fff',14,8)}
function sparks(w,h,k){
  local(()=>{c.lineCap='round';c.globalAlpha=1-k;for(let q=0;q<22;q++){const t=q/22*2*pi+.12,ca=Math.cos(t),sa=Math.sin(t),r=1.1+k*.22,l=(q%2?.11:.2)*(1-k*.4);
    path('M'+(ca*w/2*r)+' '+(20+sa*h*.95*r)+' L'+(ca*w/2*(r+l))+' '+(20+sa*h*.95*(r+l*1.9)),null,q%2?ink:red,6)}});
}
freeze=function(i,f){
  const p=people[i],left=i%2===1,cx=[775,193,747,158][i],cy=[235,229,213,218][i];
  const crash=i===3,hit=f-PLATE[i],after=f-MOVE[i],shake=hit>=0&&hit<(crash?8:5)?((crash?8:5)-hit)*(crash?2.6:1.5)*(Math.floor(hit)%2?-1:1):0;
  local(()=>{
  c.translate(0,shake);
  rect(-10,-10,980,560,'#f5efdb');c.drawImage(dots,0,-8,960,556);burst(cx,cy,i);road(f,418,left?.265:-.265);
  portrait(p,cx,cy,[1.68,1.58,1.88,1.94][i]*(1+f*.00085+.09*Math.exp(-f/3)),7);
  const o=[{x:284,y:190,s:64,b:20},{x:696,y:176,s:57,b:34},{x:300,y:184,s:104,b:30},{x:694,y:228,s:61,b:-6}][i];
  const sag=crash&&hit>=0?smooth(hit/3)*.03+smooth(after/4)*.06:0;
  speech(o.x,o.y+sag*190,E.team[i].bubbleLines,o.s,'RubikBk',MOUTH[i],{rot:-.025+sag,k:pop((f+2)/5),reach:[.42,.42,.4,.6][i],px:32,py:28,r:24,shadow:8,base:o.b,lh:o.s*1.12});
  const T0=hit+4; // הלוחית יוצאת 4 פריימים לפני ונוחתת בדיוק בפעימה
  if(T0>=0){
    const h=80,w=plate(p.name,0,0,h,{dry:true}).w,q=clamp(T0/4),z=1+(crash?2:1.5)*(1-q*q),y=PLY[i];
    let x=PX[i],rot=-.03;
    if(i===1){const n=smooth((after+1)/3);x=mix(716,672,n);rot=mix(-.085,-.03,n);
      if(after>=0&&after<7)local(()=>{c.lineCap='round';c.globalAlpha=1-after/7;for(const [dy,l] of [[-14,46],[8,70],[30,40]])path('M'+(x+w/2+18)+' '+(y+dy)+' h'+l,null,ink,6)})}
    if(crash)rot=.035-.03*smooth(after/4);
    // אביב: הלוחית מהבהבת רגע כמו תקלה
    const a5=Math.floor(after),off=i===0&&(a5===0||a5===1||a5===4),glitch=i===0&&(a5===2||a5===3||a5===5||a5===6);
    local(()=>{
      c.translate(x,y);c.rotate(rot);c.scale(z,z);c.globalAlpha=.35+.65*q;
      if(!crash&&hit>=0&&hit<7)sparks(w,h,hit/7);
      if(off)return;
      if(glitch){
        for(let k=0;k<5;k++)local(()=>{const d=[26,-34,14,-20,30][(k+a5)%5];c.beginPath();c.rect(-w,-30+k*27,2*w,27);c.clip();c.translate(d,0);plate(p.name,-w/2,-20,h,{shadow:7});tag(i,w,h)});
      }else{plate(p.name,-w/2,-20,h,{shadow:7});tag(i,w,h)}
      // טל: זכוכית מגדלת נעצרת על השם
      if(i===2&&after>=-3){
        const m=smooth((after+3)/6),R=56,lx=mix(w/2+170,-w/2+64,m),ly=mix(20,84,m);
        local(()=>{c.lineCap='round';path('M'+(lx+R*.95)+' '+(ly+R*.3)+' L'+(lx+R*2.05)+' '+(ly+R*.62),null,ink,24);path('M'+(lx+R*1.1)+' '+(ly+R*.34)+' L'+(lx+R*2.02)+' '+(ly+R*.61),null,red,12)});
        local(()=>{const g=new Path2D();g.arc(lx,ly,R,0,2*pi);c.fillStyle='#fff';c.fill(g);c.clip(g);c.translate(lx,ly);c.scale(1.35,1.35);c.translate(-lx,-ly);tag(i,w,h)});
        disc(lx,ly,R,null,ink,12);disc(lx,ly,R-1,null,'#fff',4);
      }
    });
  }
  chip(left?764:44,24);
  });
  c.drawImage(print,0,0,960,540);
};
// סיכום: לוחית ותפקיד בלבד
team=function(f){
  rect(0,0,960,540,ink);brandLogo(346,13,226,chalk,yellow);
  for(let k=0;k<2;k++){const o=k?655:30;for(let j=0;j<6;j++)rect(o+j*48,34,31,6,yellow)}
  for(let i=0;i<4;i++){
    const t=f-i*7,pos=3-i,p=people[i];if(t<0)continue;
    local(()=>{
      c.translate(pos*240,480*(1-ease((t+1)/7)));
      const panel=new Path2D('M'+(pos===0?0:18)+' 67 H'+(pos===3?240:253)+' L'+(pos===3?240:226)+' 432 H'+(pos===0?0:-9)+' Z');
      local(()=>{
        c.clip(panel);rect(-22,65,295,380,pos%2?'#f2eddf':yellow);c.drawImage(dots,-200-pos*145,-38,960,540);
        portrait(p,[136,112,123,107][i],232,[1.14,1.14,1.3,1.56][i]*(1+.09*(1-ease(t/9))),3);
        c.drawImage(print,-pos*240,0,960,540);
      });
      let h=52;const w=plate(p.name,0,0,h,{dry:true}).w;h=Math.min(h,h*206/w);
      const q=clamp((t-5)/4),z=1+.8*(1-q*q);
      if(q>0)local(()=>{c.translate(118,432);c.scale(z,z);plate(p.name,0,-h/2,h,{align:'center'})});
      T(p.role,118,506,42,yellow,NAMEF,{align:'center'});
    });
  }
};

// ציר זמן מוארך: 7 פעימות לאדם, 8 פעימות נוספות בסך הכול
const CUTS=[0,1,2,3,4].map(k=>148+k*7*BEAT),FROM=[0,45,34,44];
draw=async function(n){
  c.save();c.scale(s,s);c.lineJoin='round';
  if(n<CUTS[0])openingLogo(n-121);
  else if(n>=CUTS[4])team(n-CUTS[4]);
  else{
    const i=CUTS.findLastIndex(k=>n>=k),f=n-CUTS[i],p=people[i];
    if(f<3*BEAT){const a=f/(3*BEAT);live(i,59*a,await loadImage(filename(i,Math.round(mix(FROM[i],p.freeze,a)))))}
    else{const z=f-3*BEAT;freeze(i,z);if(z<2){c.globalAlpha=z<1?.61:.18;rect(0,0,960,540,chalk)}}
  }
  for(const k of CUTS)transition((n-k)*1.65);
  c.restore();
};
// סיום: השורה הראשונה יורדת למקום, השנייה עולה מלמטה. אותם פריימים כמו בגרסה 8 (889 עד 1006)
closing=function(f){
  local(()=>{
    c.translate(0,566*(1-smooth(f/17)));rect(0,-10,960,560,'#fff');rect(0,-10,960,10,yellow);
  });
  const [a,b]=E.endLines,F1='RubikBk',S1=Math.min(fit(a,92,F1,790),fit(b,92,F1,790)),cap=capOf(S1,F1,'ה');
  const wb=measure(b,S1,F1),r=480+wb/2,y1=182,py=25,y2=y1+34,h2=cap+py*2;
  // שורה ראשונה מחליקה למטה עם הסוויש, השנייה קופצת עם הפופ
  const t1=clamp((f-13)/13),t2=(f-45)/7;
  if(t1>0)local(()=>{c.globalAlpha=smooth(t1*2);T(a,r,y1-120*(1-ease(t1)),S1,ink,F1,{align:'right'})});
  if(t2>0)local(()=>{
    const k=.55+.45*pop(t2),cx=r+24-(wb+48)/2,cy=y2+h2/2;
    c.globalAlpha=clamp(t2*3);c.translate(cx,cy+26*(1-ease(t2)));c.scale(k,k);c.translate(-cx,-cy);
    rect(r+24-wb-48,y2,wb+48,h2,yellow);T(b,r,y2+py+cap,S1,ink,F1,{align:'right'});
  });
  local(()=>{c.globalAlpha=smooth((f-62)/16);brandLogo(369,408,193,ink,'#e33327')});
};
drawEnd=async function(n){c.save();c.scale(s,s);c.lineJoin='round';releasePedal(Math.min(n-756,119));if(n>=889)closing(n-889);c.restore()};
// הסרטון המלא: 1113 פריימים. קטע הצוות ארוך ב-106 פריימים, וכל מה שאחריו זז בהתאם
const SHIFT=106,TOTAL=1113,drawTeam=draw;
drawFull=async function(n){
  if(n>=121&&n<497+SHIFT)return drawTeam(n);
  const o=n<121?n:n-SHIFT;
  if(o>=756)return drawEnd(o);
  c.save();c.scale(s,s);c.lineJoin='round';
  if(o<121)opening(o);else if(o<597)inside(o-497);else overhead(o-497);
  c.restore();
};
// השוטים האמיתיים מ-Kling במקום תמונות הסטילס. options/shots/prep.py ו-onepedal.py מכינים את הפריימים
let SHOT=null;const shotFile=(d,f,max)=>'options/shots/'+d+'/'+String(Math.max(0,Math.min(max,Math.round(f)))).padStart(3,'0')+'.jpg';
inside=function(){c.drawImage(SHOT,0,0,960,540)};
releasePedal=function(){c.drawImage(SHOT,0,0,960,540)};
const drawPlaceholder=drawFull;
drawFull=async function(n){
  const o=n-SHIFT;
  if(o>=497&&o<611)SHOT=await loadImage(shotFile('d',o-497,115));
  else if(o>=756&&o<908)SHOT=await loadImage(shotFile('p',o-756,151));
  return drawPlaceholder(n);
};
