const fs = require('node:fs/promises');
const path = require('node:path');
const assert = require('node:assert/strict');
const root = path.resolve('outputs/vision/integrated_016');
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
  await rpc('Page.enable');await rpc('Network.enable');await rpc('Network.setCacheDisabled',{cacheDisabled:true});await rpc('Emulation.setDeviceMetricsOverride',{width:1440,height:1100,deviceScaleFactor:1,mobile:false});
  for(const [name,url,duration] of [['comparison','http://127.0.0.1:8809/review/',30],['dashboard','http://127.0.0.1:8808/vision',30]]){
   await rpc('Page.navigate',{url});await until(()=>js(`location.href===${JSON.stringify(url)} && Boolean(document.querySelector('video'))`));await js('document.querySelector("video").preload="auto"');await until(()=>js('document.querySelector("video").readyState>=1')).catch(async error=>{const detail=await js(`(()=>{const v=document.querySelector('video');return {url:location.href,ready:v.readyState,network:v.networkState,error:v.error?.code??null,src:v.currentSrc,uiError:document.getElementById('vision-error')?.textContent,resources:performance.getEntriesByType('resource').map(r=>({name:r.name,size:r.transferSize}))}})()`);await fs.writeFile(path.join(root,'browser_error.json'),JSON.stringify(detail,null,2));console.log(JSON.stringify(detail));throw error;});
   assert.equal(await js('document.querySelector("video").duration'),duration);
   await js('document.querySelector("video").play().then(()=>true)');await until(()=>js('document.querySelector("video").currentTime>.15'));await js('document.querySelector("video").pause()');
   await js('new Promise(resolve=>{const v=document.querySelector("video");v.addEventListener("seeked",()=>resolve(true),{once:true});v.currentTime=1.1})');
   if(name==='dashboard'){assert.equal(await js('document.getElementById("vision-error").hidden'),true);const timeline=await(await fetch('http://127.0.0.1:8808/vision/data.json')).json();assert.equal(timeline.frames.length,750);results.timeline_frames=750;
    for(const index of [0,13,160,585,749]){
     await js(`new Promise(resolve=>{const v=document.querySelector('video');v.addEventListener('seeked',()=>requestAnimationFrame(()=>resolve(true)),{once:true});v.currentTime=${(index+.1)/25}})`);
     const shown=await js('({ball:document.getElementById("vision-ball").textContent,owner:document.getElementById("vision-owner").textContent,coverage:document.getElementById("vision-control-coverage").textContent})');
     const frame=timeline.frames[index];assert.equal(shown.ball,frame.ball?'رُصدت':'غير معروف');assert.equal(shown.owner,frame.possession.track_id?`معرّف ${frame.possession.track_id}`:'—');assert.equal(shown.coverage,`${(100*frame.possession.control_coverage).toFixed(1)}%`);
    }
    results.synchronized_seeks=[0,13,160,585,749];}
   results[name]={duration,playback:true,seek:true,media_error:await js('document.querySelector("video").error?.code??null')};
   const screenshot=await rpc('Page.captureScreenshot',{format:'png'});await fs.writeFile(path.join(root,`review/${name}_browser.png`),Buffer.from(screenshot.data,'base64'));
  }
  await fs.writeFile(path.join(root,'browser_verification.json'),JSON.stringify(results,null,2));console.log(JSON.stringify(results));
 }finally{ws.close();await fetch(`http://127.0.0.1:${port}/json/close/${target.id}`).catch(()=>{});}
})().catch(e=>{console.error(e);process.exitCode=1});
