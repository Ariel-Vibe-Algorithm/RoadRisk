// הסרטון המלא: node options/full.cjs  או  node options/full.cjs frames 160 170 ...
const fs=require('fs'),path=require('path'),Module=require('module'),{once}=require('events');
const V='V',root=path.resolve(__dirname,'..'),dir=path.join(__dirname,V);
const {GlobalFonts,createCanvas}=require(path.join(root,'node_modules/@napi-rs/canvas'));
let b=fs.readFileSync(path.join(__dirname,'build.cjs'),'utf8').split('const picks')[0].replace("process.argv[2]","'V'");
const loader=new Module(path.join(__dirname,'_l.cjs'));loader.filename=path.join(__dirname,'_l.cjs');loader.paths=Module._nodeModulePaths(__dirname);loader._compile(b+'\nmodule.exports=m.exports;',loader.filename);
const M=loader.exports,N=1113;
(async()=>{
  await M.boot();
  if(process.argv[2]==='frames'){for(const n of process.argv.slice(3).map(Number)){await M.drawFull(n);fs.writeFileSync(path.join(dir,'f'+String(n).padStart(4,'0')+'.jpg'),M.surface.toBuffer('image/jpeg',86))}return}
  const ff=require('child_process').spawn('ffmpeg',['-y','-loglevel','error','-f','rawvideo','-pix_fmt','rgba','-s','1920x1080','-r','30','-i','pipe:0','-vf','scale=in_range=full:out_range=tv:out_color_matrix=bt709,format=yuv420p','-colorspace','bt709','-color_primaries','bt709','-color_trc','bt709','-c:v','libx264','-crf','12','-preset','ultrafast',process.argv[2]||path.join(__dirname,'full-master.mp4')],{stdio:['pipe','inherit','inherit']});
  const done=once(ff,'close');
  for(let n=0;n<N;n++){await M.drawFull(n);if(!ff.stdin.write(Buffer.from(M.surface.data())))await once(ff.stdin,'drain')}
  ff.stdin.end();if((await done)[0]!==0)throw Error('ffmpeg');
})().catch(e=>{console.error(e);process.exit(1)});
