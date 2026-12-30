/* מעטפת משותפת: במה 1920×1080, מקשים, סרטון הפתיחה, הערות דובר, והאפליקציה החיה */
const $=(s,r=document)=>r.querySelector(s);
/* טווח מספרים בתוך עברית: הקטן תמיד משמאל */
const R=t=>String(t).replace(/\u2066?(\d(?:[\d:.]*\d)?)–(\d(?:[\d:.]*\d)?)\u2069?/g,'\u2066$1–$2\u2069');
{const w=document.createTreeWalker(document.getElementById('stage'),4);let n;while(n=w.nextNode())if(n.data.includes('–'))n.data=R(n.data)}
const Deck={i:0,steps:[],busy:0,app:{state:null,ready:false,want:null}};
(function(){
  const stage=$('#stage');
  Deck.fit=()=>{const k=Math.min(innerWidth/1920,innerHeight/1080);Deck.scale=k;stage.style.transform=`translate(${(innerWidth-1920*k)/2}px,${(innerHeight-1080*k)/2}px) scale(${k})`;Deck.onfit&&Deck.onfit(k)};
  addEventListener('resize',Deck.fit);
  const notes=document.createElement('div');notes.id='notes';notes.hidden=true;document.body.append(notes);
  const hint=document.createElement('div');hint.id='hint';hint.textContent='רווח או חץ: קדימה · חץ אחורה · F מסך מלא · N הערות דובר';document.body.append(hint);
  const css=document.createElement('style');css.textContent=`html,body{margin:0;height:100%;overflow:hidden;background:#000}
#stage{position:absolute;left:0;top:0;width:1920px;height:1080px;transform-origin:0 0;overflow:hidden;user-select:none;-webkit-user-select:none}
#stage [hidden]{display:none!important}
#notes{position:fixed;inset:auto 0 0 0;max-height:46vh;overflow:auto;background:rgba(12,13,16,.94);color:#f3f1ea;font:20px/1.55 Arial,sans-serif;padding:18px 26px 22px;direction:rtl;white-space:pre-line;z-index:90}
#notes b{color:#ffd23c}#hint{position:fixed;left:50%;bottom:14px;transform:translateX(-50%);background:rgba(12,13,16,.8);color:#f3f1ea;font:15px/1 Arial,sans-serif;padding:11px 16px;border-radius:99px;direction:rtl;z-index:91;transition:opacity .5s;pointer-events:none;white-space:nowrap}
#black{position:fixed;inset:0;background:#000;z-index:95}
#opening{position:absolute;inset:0;z-index:50;background:#fff}#opening img,#opening video{position:absolute;inset:0;width:100%;height:100%;object-fit:cover}
#phone{position:absolute;z-index:20;overflow:hidden;background:#0f1519;transition:left .7s cubic-bezier(.6,0,.2,1),top .7s cubic-bezier(.6,0,.2,1),width .7s cubic-bezier(.6,0,.2,1),height .7s cubic-bezier(.6,0,.2,1),opacity .45s,border-radius .7s;opacity:0;pointer-events:none}
#phone.on{opacity:1;pointer-events:auto}#phone iframe{position:absolute;left:0;top:0;border:0;transform-origin:0 0;background:#0f1519}
@media(max-width:700px){#hint{font-size:12px}}`;document.head.append(css);
  const esc=t=>t.replace(/[&<>]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;'}[c])).replace(/\*\*(.+?)\*\*/g,'<b>$1</b>');
  const showNotes=()=>{notes.innerHTML=R(esc(`${Deck.i+1}/${Deck.steps.length}  `+(Deck.steps[Deck.i].notes||'')))};
  let hideT;const poke=()=>{hint.style.opacity=1;clearTimeout(hideT);hideT=setTimeout(()=>hint.style.opacity=0,2600)};
  Deck.go=(n,quick)=>{n=Math.max(0,Math.min(Deck.steps.length-1,n));const a=Deck.steps[Deck.i],b=Deck.steps[n],from=Deck.i;if(Deck.started&&n===from)return;
    if(Deck.started)a.leave&&a.leave(n);Deck.i=n;document.body.dataset.step=b.id;b.enter&&b.enter({from:Deck.started?from:-1,quick,back:Deck.started&&n<from});Deck.started=true;showNotes();
    try{history.replaceState(null,'','#s'+(n+1))}catch(e){}};
  // שלב יכול לבלוע לחיצה (חשיפה פנימית): next() מחזיר true אם טופל
  Deck.next=()=>{const s=Deck.steps[Deck.i];if(s.next&&s.next())return;Deck.go(Deck.i+1)};
  Deck.prev=()=>{const s=Deck.steps[Deck.i];if(s.prev&&s.prev())return;Deck.go(Deck.i-1)};
  const key=(k,e)=>{if(k==='ArrowRight'||k==='PageDown'||k===' '||k==='Enter'){Deck.next();return 1}if(k==='ArrowLeft'||k==='PageUp'){Deck.prev();return 1}
    if(k==='Home'){Deck.go(0);return 1}
    if(/^[fFכ]$/.test(k)){document.fullscreenElement?document.exitFullscreen():document.documentElement.requestFullscreen?.().catch(()=>{});return 1}
    if(/^[nNמ]$/.test(k)){notes.hidden=!notes.hidden;return 1}
    if(/^[bBנ]$/.test(k)){const x=$('#black');if(x)x.remove();else{const d=document.createElement('div');d.id='black';document.body.append(d)}return 1}
    const s=Deck.steps[Deck.i];if(s.key&&s.key(k,e))return 1;if(Deck.anykey&&Deck.anykey(k,e))return 1};
  addEventListener('keydown',e=>{if(e.metaKey||e.ctrlKey||e.altKey||e.target.closest?.('input'))return;if(e.repeat&&e.key!=='ArrowUp'&&e.key!=='ArrowDown'){if(Deck.holdKey&&e.key===Deck.holdKey)e.preventDefault();return}if(key(e.key,e))e.preventDefault()});
  stage.addEventListener('click',e=>{if(e.target.closest('[data-live],button,input,#phone'))return;Deck.next()});
  addEventListener('mousemove',poke);
  // --- סרטון הפתיחה ---
  const op=document.createElement('div');op.id='opening';op.innerHTML='<img src="opening.jpg" alt="היכרות עם הצוות"><video src="opening.mp4" preload="auto" playsinline hidden></video>';op.hidden=/^#s([2-9]|\d\d)$/.test(location.hash);stage.append(op);const v=$('video',op);
  Deck.opening={id:'opening',notes:`**לפני שמתחילים:** השקופית הזאת משעממת בכוונה. לעמוד בשקט שלוש שניות.\n**לחיצה** מפעילה את הסרטון, 37 שניות עם סאונד. הוא נעצר על "תרימו את העיניים אלינו". לחכות רגע, ואז **לחיצה**.\nלחיצה באמצע הסרטון מדלגת עליו.`,
    enter(){op.hidden=false;op.style.opacity=1;v.hidden=true;v.pause();try{v.currentTime=0}catch(e){}Deck.played=0},
    next(){if(Deck.played){if(performance.now()-Deck.played<1500)return true;return false}Deck.played=performance.now();v.hidden=false;const p=v.play();p&&p.catch(()=>{Deck.played=0;v.hidden=true;Deck.go(1)});return true},
    leave(){v.pause();op.hidden=true}};
  // --- האפליקציה החיה ---
  const ph=document.createElement('div');ph.id='phone';ph.dataset.live='';ph.innerHTML='<iframe src="app/index.html" title="האפליקציה RoadRisk IL"></iframe>';stage.append(ph);const fr=$('iframe',ph);
  const send=m=>fr.contentWindow&&fr.contentWindow.postMessage(m,'*');
  // rect: מיקום על הבמה, w: רוחב המסך שהאפליקציה "חושבת" שיש לה
  Deck.app.place=(x,y,w,h,vw,r=0)=>{const k=w/vw;Object.assign(ph.style,{left:x+'px',top:y+'px',width:w+'px',height:h+'px',borderRadius:r+'px'});fr.style.width=vw+'px';fr.style.height=h/k+'px';fr.style.transform=`scale(${k})`;ph.classList.add('on')};
  Deck.app.hide=()=>{ph.classList.remove('on');if(document.activeElement===fr)fr.blur();focus()};
  Deck.app.show=(road,km,day,block)=>{Deck.app.want={rr:'show',road,km,day,block};Deck.app.ready&&send(Deck.app.want)};
  Deck.app.entry=()=>{Deck.app.want={rr:'entry'};Deck.app.ready&&send(Deck.app.want)};
  Deck.app.find=()=>{Deck.app.want={rr:'find'};Deck.app.ready&&send(Deck.app.want)};
  Deck.app.el=ph;
  addEventListener('message',e=>{if(e.source!==fr.contentWindow||!e.data)return;const m=e.data;if(m.rr==='ready'){Deck.app.ready=true;if(Deck.app.want)send(Deck.app.want)}if(m.rr==='state'){Deck.app.state=m;Deck.app.onstate&&Deck.app.onstate(m)}if(m.rr==='key'){focus();if(m.key==='Escape')return;key(m.key)}});
  Deck.start=()=>{Deck.fit();const m=/^#s(\d+)$/.exec(location.hash);poke();Deck.go(m?+m[1]-1:0,true)};
  Deck.time=(d,b)=>R(`${['א׳–ה׳','שישי','שבת'][d]}, ${String(b*3).padStart(2,'0')}:00–${String(b*3+3).padStart(2,'0')}:00`);
  Deck.nowT=()=>{const p=Object.fromEntries(new Intl.DateTimeFormat('en-GB',{timeZone:'Asia/Jerusalem',weekday:'short',hour:'2-digit',minute:'2-digit',hourCycle:'h23'}).formatToParts(new Date()).map(a=>[a.type,a.value]));return{day:p.weekday==='Fri'?1:p.weekday==='Sat'?2:0,block:Math.floor(+p.hour/3),txt:p.hour+':'+p.minute}};
})();
/* חישובים על הנתונים, זהים לאלה שבאפליקציה */
const Data=(()=>{const D=window.RR_DATA,KX=111.32*Math.cos(31.5*Math.PI/180),KY=110.9;
  const seg=D.segments.map((s,i)=>({i,road:s[0],km:s[1],lat:s[2],lon:s[3],X:(s[3]-35)*KX,Y:(31.5-s[2])*KY,past:s[4],v:s[6].map(a=>a/D.scale)}));
  const roads=new Map();seg.forEach(s=>{roads.has(s.road)||roads.set(s.road,[]);roads.get(s.road).push(s)});
  const avg=[...Array(24)].map((_,i)=>seg.reduce((t,s)=>t+s.v[i],0)/seg.length);
  const ratio=(s,d,b)=>s.v[d*8+b]/avg[d*8+b];
  // המקומות החזקים עכשיו, לא יותר מאחד לכל כביש
  const hottest=(d,b,n)=>{const best=new Map();seg.forEach(s=>{const r=ratio(s,d,b),o=best.get(s.road);if(!o||r>o[1])best.set(s.road,[s,r])});return[...best.values()].sort((a,b)=>b[1]-a[1]).slice(0,n)};
  return{D,seg,roads,avg,ratio,hottest,KX,KY}})();
