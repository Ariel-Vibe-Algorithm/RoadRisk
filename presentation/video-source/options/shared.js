// משותף לשלוש החלופות: טקסט בפרופורציות טבעיות, בלי מתיחה. נטען אחרי render.cjs.
const MOUTH=[[715,362],[230,345],[730,350],[187,297]];
function fnt(size,font){return size+'px "'+font+'"'}
function measure(str,size,font,track=0){
  let r;local(()=>{c.font=fnt(size,font);c.letterSpacing=track+'px';r=c.measureText(str).width-track});return r;
}
function capOf(size,font,ref){let r;local(()=>{c.font=fnt(size,font);r=c.measureText(ref).actualBoundingBoxAscent});return r}
function fit(str,size,font,max){const w=measure(str,size,font);return w>max?size*max/w:size}
// כותב טקסט. y הוא קו הבסיס. אם הטקסט רחב מ-max הוא קטן כולו, ולא נדחס לרוחב.
function T(str,x,y,size,color,font,o={}){
  if(o.max)size=fit(str,size,font,o.max);
  local(()=>{
    c.font=fnt(size,font);c.direction=/[\u0590-\u05ff]/.test(str)?'rtl':'ltr';c.textAlign=o.align||'left';
    if(o.track)c.letterSpacing=o.track+'px';
    if(o.stroke){c.strokeStyle=color;c.lineWidth=o.stroke;c.lineJoin='round';c.strokeText(str,x,y)}
    if(!o.hollow){c.fillStyle=color;c.fillText(str,x,y)}
  });
  return size;
}
const isHeb=s=>/[\u0590-\u05ff]/.test(s);
// קופסה שנצמדת לטקסט. x הוא הקצה השמאלי, או הימני כאשר align='right'.
function slab(str,x,y,size,font,bg,fg,px,py,o={}){
  const cap=capOf(size,font,o.ref||(isHeb(str)?'ה':'H')),w=measure(str,size,font)+px*2+(o.extra||0);
  let desc=0;if(/[קןךףץ]/.test(str))local(()=>{c.font=fnt(size,font);desc=c.measureText(str).actualBoundingBoxDescent});
  const h=cap+py+Math.max(py,desc+py*.55);
  const left=o.align==='right'?x-w:o.align==='center'?x-w/2:x;
  if(o.shadow)rect(left+o.shadow,y+o.shadow,w,h,ink);
  rect(left,y,w,h,bg);
  T(str,o.align==='right'?left+w-px:left+px+(o.align==='right'?0:0),y+py+cap,size,fg,font,{align:o.align==='right'?'right':'left',stroke:o.stroke});
  return {x:left,y,w,h,b:y+h};
}
// לוגו עם IL נפרד מהחצים, תמיד באותו ריבוע אדום
function brandLogo(x,y,w,color,accent){
  logo(x,y,w,color,accent);
  const k=w/200;
  local(()=>{
    c.translate(x+203*k,y+3.5*k);c.transform(1,0,-.15,1,0,0);
    rect(0,0,27*k,31*k,red);
    T(E.brand.suffix,13.5*k,25.5*k,27*k,chalk,F.display,{align:'center'});
  });
}
function chip(x,y,w=128){
  local(()=>{c.translate(x,y);c.transform(1,0,-.12,1,0,0);rect(0,0,w*1.15+22,w*.2+13,ink);brandLogo(12,5,w,chalk,yellow)});
}
// בועת דיבור שהזנב שלה באמת מכוון לפה
function speech(cx,cy,lines,size,font,mouth,o={}){
  const lh=o.lh||size*1.06,cap=capOf(size,font,'ה');
  const topH=o.top?o.top.size*1.2:0;
  const tw=Math.max(...lines.map(l=>measure(l,size,font)),o.top?measure(o.top.text,o.top.size,font):0);
  const w=tw+(o.px||28)*2,h=cap+lh*(lines.length-1)+(o.py||22)*2+topH;
  local(()=>{
    c.translate(cx,cy);c.rotate(o.rot||0);c.scale(o.k??1,o.k??1);
    let mx=mouth[0]-cx,my=mouth[1]-cy;const reach=o.reach||.6;
    const side=Math.sign(mx),ex=side*w/2,top=o.from==='top';
    const box=new Path2D();box.roundRect(-w/2,-h/2,w,h,o.r||18);
    const tail=new Path2D();
    if(top){const bx=o.base??side*(w/2-70);tail.moveTo(bx-20,-h/2+6);tail.lineTo(mix(bx,mx,reach),mix(-h/2,my,reach));tail.lineTo(bx+20,-h/2+6)}
    else{const by=o.base??-h*.12;tail.moveTo(ex-side*6,by-15);tail.lineTo(mix(ex,mx,reach),mix(by,my,reach));tail.lineTo(ex-side*6,by+15)}
    tail.closePath();
    const sh=o.shadow??7;
    if(sh)local(()=>{c.translate(sh,sh);path(box,ink,ink,8)});
    path(box,null,ink,9);path(tail,null,ink,9);path(box,'#fff');path(tail,'#fff');
    if(o.top)T(o.top.text,0,-h/2+(o.py||22)+o.top.size*.68,o.top.size,'#4c5054',font,{align:'center'});
    lines.forEach((l,j)=>T(l,0,-h/2+(o.py||22)+topH+cap+j*lh,size,ink,font,{align:'center'}));
  });
  return {w,h};
}
// פתיחה: יבשה בכוונה, אבל נקייה
opening=function(f){
  rect(0,0,960,540,'#fff');rect(0,0,960,11,'#203a63');rect(0,498,960,42,'#e5ebf3');
  const O=E.opening,D='AlefB';
  T(O.footerLeft||E.brand.name,48,526,19,'#34506d',D);
  T(O.school,912,526,19,'#34506d',D,{align:'right'});
  T(O.heading,480,190,64,'#1e3967',D,{align:'center'});
  rect(174,222,612,2,'#aabcd2');
  const line=O.typing;
  const keyframes=[8,11,14,17,20,26,31,34,38,42,46,50,53,56,60,64,67,70,72,75,81,87];
  const chars=line.slice(0,Math.round(line.length*keyframes.filter(t=>f>=t).length/keyframes.length));
  const full=measure(line,40,D),right=480+full/2;
  T(chars,right,294,40,'#444755',D,{align:'right'});
  if(f<77||(f>=84&&f<95))rect(right-measure(chars||' ',40,D)-6,260,2.5,44,ink);
  if(f<84)return;
  const hover=f>=110,press=f>=118,sf=isHeb(O.skip)?'HeeboX':'InterB';
  local(()=>{
    c.translate(730,424);const z=pop((f-84)/8)*(press?.92:1);c.scale(z,z);
    rect(-118,-33,236,66,hover?yellow:ink);
    const size=fit(O.skip,27,sf,158);
    if(isHeb(O.skip)){T(O.skip,100,9,size,hover?ink:'white',sf,{align:'right'});local(()=>{c.translate(-72,-12);c.scale(-1,1);arrows(0,0,24,hover?ink:yellow,2)})}
    else{T(O.skip,-100,9,size,hover?ink:'white',sf);arrows(72,-12,24,hover?ink:yellow,2)}
  });
  const slide=smooth((f-90)/23);
  local(()=>{
    c.translate(mix(361,768,slide),mix(353,434,slide)-Math.sin(slide*Math.PI)*50-13*Math.sin(pi*clamp((f-85)/7)));
    if(press)c.scale(.83,.83);
    path('M0 0 L4 48 16 37 26 56 35 51 25 33 42 31 Z',ink,'white',3);
  });
};
openingLogo=function(f){
  rect(0,0,960,540,yellow);c.drawImage(dots,0,0,960,540);
  road(f,257,-.44);road(f,302,.42);
  local(()=>{
    c.translate(480,270);c.rotate(-.065);const k=pop((f+1)/8)+.004*f;c.scale(k,k);
    rect(-560,-104,1120,208,ink);brandLogo(-338,-62,590,chalk,yellow);
  });
  c.drawImage(print,0,0,960,540);
};
// התראה: אותו מיקום ואותה כניסה, היררכיה גדולה יותר
notifyDriver=function(f){
  const M=E.map,bold=E.ui?.alertFont||'HeeboBk',med=E.ui?.actionFont||'HeeboM';
  local(()=>{
    c.translate(480,92-200*(1-ease((f+1)/8)));
    c.shadowColor='#00000090';c.shadowBlur=30;c.shadowOffsetY=9;
    rounded(-352,-72,704,144,28,'#fffafa',null);c.shadowBlur=0;c.shadowOffsetY=0;c.shadowColor='transparent';
    rounded(-352,-72,704,144,28,null,'#fb3b40',5);
    rounded(232,-46,92,92,22,'#e52f34');
    path('M278 -29 L310 26 H246Z',white,white,5);rounded(274.5,-14,7,21,3,red);disc(278,16,4,red);
    T(E.brand.name,212,-35,19,'#a02025','InterB',{align:'right'});
    T(M.time,-324,-35,19,'#6d6b6b','HeeboB',{align:'left'});
    T(M.alert,212,8,E.ui?.alertSize||41,ink,bold,{align:'right',max:530});
    T(M.action,212,46,E.ui?.actionSize||31,'#34383d',med,{align:'right',max:530});
  });
};
function closeBase(f,body){
  local(()=>{
    const v=smooth(f/17);c.translate(0,566*(1-v));
    rect(0,-10,960,560,'#fff');rect(0,-10,960,10,yellow);
    c.globalAlpha=ease((f-10)/13);c.translate(0,12*(1-ease((f-10)/18)));
    body(ease((f-15)/17));
  });
}
