// node options/build.cjs A [frames...]  מייצר פריימים לחלופה אחת בלבד. לא נוגע ב-render.cjs ולא מרנדר וידאו.
const fs=require('fs'),path=require('path'),Module=require('module');
const V=process.argv[2],root=path.resolve(__dirname,'..'),dir=path.join(__dirname,V);
const {GlobalFonts}=require(path.join(root,'node_modules/@napi-rs/canvas'));
const add=(f,n)=>GlobalFonts.registerFromPath(path.join(__dirname,'fonts',f),n);
add('Alef_700Bold.ttf','AlefB');add('Heebo_500Medium.ttf','HeeboM');add('Heebo_700Bold.ttf','HeeboB');add('Heebo_800ExtraBold.ttf','HeeboX');add('Heebo_900Black.ttf','HeeboBk');
add('Rubik_900Black.ttf','RubikBk');add('Karantina_700Bold.ttf','Karantina');
GlobalFonts.registerFromPath(path.join(root,'fonts/Inter_700Bold.ttf'),'InterB');
let src=fs.readFileSync(path.join(root,'render.cjs'),'utf8');
src=src.replace("require('./edit.json')","require('./options/"+V+"/edit.json')");
src=src.replace(/async function main\(\)\{[\s\S]*$/,'');
src+=fs.readFileSync(path.join(__dirname,'shared.js'),'utf8')+fs.readFileSync(path.join(dir,'design.js'),'utf8')+`
async function boot(){await loadPhotography();
 for(const [i,p] of people.entries()){const im=await loadImage(filename(i,p.freeze));p.outline=new Path2D(p.mask);
  p.portrait=layer(1080,1920,()=>{c.filter='contrast(1.15) saturate(1.07) brightness(1.055)';c.imageSmoothingQuality='high';c.drawImage(im,0,0,1080,1920);});}}
module.exports={boot,draw,drawFull:typeof drawFull==="undefined"?null:drawFull,drawEnd:typeof drawEnd==="undefined"?null:drawEnd,surface,W,H};`;
const m=new Module(path.join(root,'_'+V+'.cjs'));m.filename=path.join(root,'_'+V+'.cjs');m.paths=Module._nodeModulePaths(root);m._compile(src,m.filename);
const picks=process.argv.length>3?process.argv.slice(3).map(Number):[95,136,165,201,232,265,296,331,364,399,480,726,940];
(async()=>{await m.exports.boot();for(const n of picks){await m.exports.draw(n);fs.writeFileSync(path.join(dir,String(n).padStart(4,'0')+'.jpg'),m.exports.surface.toBuffer('image/jpeg',93))}})().catch(e=>{console.error(e);process.exit(1)});
