const assert = require('node:assert/strict');
const fs = require('node:fs/promises');
const path = require('node:path');
const url = process.env.CONTROL_DASHBOARD_URL || 'http://127.0.0.1:8800';
async function until(fn) { for (let i=0;i<300;i++) { try { const r=await fn(); if(r)return r; } catch {} await new Promise(r=>setTimeout(r,100)); } throw Error('Browser timeout'); }
(async()=>{
 const target=await until(async()=> {
  const port=(await fs.readFile(path.join(process.env.CONTROL_BROWSER_PROFILE,'DevToolsActivePort'),'utf8')).split('\n')[0];
  return (await (await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(p=>p.type==='page' && p.url===url+'/vision');
 });
 const ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise(r=>ws.onopen=r);
 let id=0;const pending=new Map();ws.onmessage=e=>{const r=JSON.parse(e.data);pending.get(r.id)?.(r);};
 const rpc=(method,params={})=>new Promise((resolve,reject)=>{const key=++id;pending.set(key,r=>{pending.delete(key);r.error?reject(Error(JSON.stringify(r.error))):resolve(r.result)});ws.send(JSON.stringify({id:key,method,params}));});
 const js=async(expression)=>{const r=await rpc('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});if(r.exceptionDetails)throw Error(JSON.stringify(r.exceptionDetails));return r.result.value;};
 try {
  await until(()=>js('Boolean(document.querySelector("video"))'));
  await js('document.querySelector("video").preload="auto"');
  await until(()=>js('document.querySelector("video").readyState>=1'));
  const data=await(await fetch(url+'/vision/data.json')).json();
  assert.equal(await js('document.querySelector("video").duration'),data.frames.length/data.fps);
  assert.equal(await js('document.getElementById("vision-error").hidden'),true);
  await js('document.querySelector("video").play().then(()=>true)');await until(()=>js('document.querySelector("video").currentTime>.15'));await js('document.querySelector("video").pause()');
  for(const n of [273,0,49,206,291,324]) {
   await js(`new Promise(resolve=>{const v=document.querySelector('video');v.addEventListener('seeked',()=>requestAnimationFrame(()=>resolve(true)),{once:true});v.currentTime=${(n+.1)/data.fps};})`);
   const shown=await js('({position:document.getElementById("vision-position").textContent,owner:document.getElementById("vision-owner").textContent,reason:document.getElementById("vision-control-reason").textContent,coverage:document.getElementById("vision-control-coverage").textContent})');
   assert(shown.position.includes(` ${data.frames[n].source_frame} ·`));
   const p=data.frames[n].possession;
   assert.equal(shown.owner,p.track_id?`معرّف ${p.track_id}`:'—');
   assert.equal(shown.coverage,`${(p.control_coverage*100).toFixed(1)}%`);
   assert(shown.reason.length>5);
   if(p.reason==='context_contested') assert(shown.reason.includes('المكبّر'));
   assert.equal(await js('document.getElementById("vision-control-share").textContent'), 'لا توجد مدة محسومة كافية لعرض الحصص');
  }
  await js(`new Promise(resolve=>{const v=document.querySelector('video');v.addEventListener('seeked',()=>requestAnimationFrame(()=>resolve(true)),{once:true});v.currentTime=${273.1/data.fps};})`);
  await js('window.__createObjectURL=URL.createObjectURL;URL.createObjectURL=b=>{window.__controlBlob=b;return window.__createObjectURL(b)};HTMLAnchorElement.prototype.click=function(){};document.getElementById("vision-export").click()');
  const exported=await js('window.__controlBlob.text().then(JSON.parse)');
  assert.equal(exported.through_source_frame,273);assert.equal(exported.frames.length,274);assert.equal(exported.method,'causal_visible_foot_control');assert.equal(exported.source_sha256,data.source_sha256);
  const shot=await rpc('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});await fs.writeFile((process.env.CONTROL_SCREENSHOT_PATH || 'outputs/vision/possession_v2/dashboard.png'),Buffer.from(shot.data,'base64'));
  console.log(JSON.stringify({playback:true,backward_seek:true,ownership:true,coverage:true,export_prefix_frames:exported.frames.length,source_hash:true}));
 } catch(error) { console.error(await js('({state:document.querySelector("video").readyState,error:document.querySelector("video").error?.message,display:document.getElementById("vision-error").textContent})'));throw error; } finally {ws.send(JSON.stringify({id:++id,method:'Browser.close'}));ws.close();}
})().catch(e=>{console.error(e);process.exitCode=1;});
