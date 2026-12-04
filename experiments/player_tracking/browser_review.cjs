const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const root = path.resolve('outputs/vision/player_tracking_015');
async function until(fn){for(let n=0;n<150;n++){try{const r=await fn();if(r)return r;}catch{}await new Promise(r=>setTimeout(r,100));}throw Error('Browser timeout');}
(async()=>{
 const port=await until(async()=>Number((await fs.readFile(path.join(root,'browser-profile/DevToolsActivePort'),'utf8')).split('\n')[0]));
 let target=(await(await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(p=>p.type==='page');
 if(!target)target=await(await fetch(`http://127.0.0.1:${port}/json/new?about:blank`,{method:'PUT'})).json();
 const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);let next=0;const pending=new Map();ws.onmessage=e=>{const r=JSON.parse(e.data);pending.get(r.id)?.(r);};
 const rpc=(method,params={})=>new Promise((resolve,reject)=>{const id=++next;pending.set(id,r=>{pending.delete(id);r.error?reject(Error(JSON.stringify(r.error))):resolve(r.result)});ws.send(JSON.stringify({id,method,params}));});
 const js=async(expression)=>{const r=await rpc('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value;};
 const results={};
 try{
  await rpc('Page.enable');await rpc('Emulation.setDeviceMetricsOverride',{width:1440,height:1100,deviceScaleFactor:1,mobile:false});
  for(const [name,url,duration] of [['comparison','http://127.0.0.1:8807/review/',8],['dashboard','http://127.0.0.1:8806/vision',13]]){
   await rpc('Page.navigate',{url});await until(()=>js(`location.href===${JSON.stringify(url)} && Boolean(document.querySelector('video'))`));await js('document.querySelector("video").preload="auto"');await until(()=>js('document.querySelector("video").readyState>=1'));
   assert.equal(await js('document.querySelector("video").duration'),duration);
   await js('document.querySelector("video").play().then(()=>true)');await until(()=>js('document.querySelector("video").currentTime>.15'));await js('document.querySelector("video").pause()');
   await js('new Promise(resolve=>{const v=document.querySelector("video");v.addEventListener("seeked",()=>resolve(true),{once:true});v.currentTime=1.1})');
   if(name==='dashboard'){assert.equal(await js('document.getElementById("vision-error").hidden'),true);const timeline=await(await fetch('http://127.0.0.1:8806/vision/data.json')).json();assert.equal(timeline.frames.length,325);results.timeline_frames=325;}
   results[name]={duration,playback:true,seek:true,media_error:await js('document.querySelector("video").error?.code??null')};
   const screenshot=await rpc('Page.captureScreenshot',{format:'png'});await fs.writeFile(path.join(root,`review/${name}_browser.png`),Buffer.from(screenshot.data,'base64'));
  }
  await fs.writeFile(path.join(root,'browser_verification.json'),JSON.stringify(results,null,2));console.log(JSON.stringify(results));
 }finally{ws.close();await fetch(`http://127.0.0.1:${port}/json/close/${target.id}`).catch(()=>{});}
})().catch(e=>{console.error(e);process.exitCode=1});
