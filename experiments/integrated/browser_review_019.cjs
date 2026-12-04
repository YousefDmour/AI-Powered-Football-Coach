const fs=require('node:fs/promises');
const path=require('node:path');
const assert=require('node:assert/strict');
const {spawn}=require('node:child_process');
const root=path.resolve('outputs/vision/context_019');
const profile=path.join(root,`browser_profile_${Date.now()}`);
const chrome='C:/Program Files/Google/Chrome/Application/chrome.exe';
async function until(fn){for(let i=0;i<200;i++){try{const value=await fn();if(value)return value;}catch{}await new Promise(r=>setTimeout(r,100));}throw Error('Browser condition timed out');}
(async()=>{
 await fs.mkdir(profile,{recursive:true});
 const child=spawn(chrome,['--headless=new','--disable-gpu','--disable-background-networking','--no-first-run','--no-default-browser-check','--remote-debugging-port=0',`--user-data-dir=${profile}`,'about:blank'],{windowsHide:true,stdio:'ignore'});
 let ws;const result={browser_pid:child.pid,browser_profile:profile};
 try{
  const port=await until(async()=>Number((await fs.readFile(path.join(profile,'DevToolsActivePort'),'utf8')).split('\n')[0]));
  const target=await until(async()=>(await(await fetch(`http://127.0.0.1:${port}/json/list`)).json()).find(t=>t.type==='page'));
  ws=new WebSocket(target.webSocketDebuggerUrl);await new Promise((resolve,reject)=>{ws.onopen=resolve;ws.onerror=reject;});
  let id=0;const pending=new Map();ws.onmessage=e=>{const data=JSON.parse(e.data);pending.get(data.id)?.(data);};
  const rpc=(method,params={})=>new Promise((resolve,reject)=>{const n=++id;pending.set(n,data=>{pending.delete(n);data.error?reject(Error(JSON.stringify(data.error))):resolve(data.result);});ws.send(JSON.stringify({id:n,method,params}));});
  const js=async expression=>{const data=await rpc('Runtime.evaluate',{expression,returnByValue:true,awaitPromise:true,userGesture:true});if(data.exceptionDetails)throw Error(JSON.stringify(data.exceptionDetails));return data.result.value;};
  result.browser=(await rpc('Browser.getVersion')).product;
  await rpc('Page.enable');await rpc('Network.enable');await rpc('Network.setCacheDisabled',{cacheDisabled:true});
  await rpc('Emulation.setDeviceMetricsOverride',{width:1440,height:1100,deviceScaleFactor:1,mobile:false});
  for(const [name,url,media] of [['comparison','http://127.0.0.1:8821/review187/','http://127.0.0.1:8821/review187/comparison.webm'],['dashboard','http://127.0.0.1:8820/vision','http://127.0.0.1:8820/vision/clip.webm']]){
   await rpc('Page.navigate',{url});await until(()=>js(`location.href===${JSON.stringify(url)} && Boolean(document.querySelector('video'))`));
   await js('document.querySelector("video").preload="auto"');await until(()=>js('document.querySelector("video").readyState>=1'));
   assert.equal(await js('document.querySelector("video").duration'),12);
   await js('document.querySelector("video").play().then(()=>true)');await until(()=>js('document.querySelector("video").currentTime>.15'));await js('document.querySelector("video").pause()');
   await js('new Promise(resolve=>{const v=document.querySelector("video");v.addEventListener("seeked",()=>resolve(true),{once:true});v.currentTime=1.1})');
   const range=await fetch(media,{headers:{Range:'bytes=1000-1999'}});assert.equal(range.status,206);assert.equal(Number(range.headers.get('content-length')),1000);assert.equal((await range.arrayBuffer()).byteLength,1000);
   result[name]={duration:12,playback:true,seek:true,range_status:range.status,media_error:await js('document.querySelector("video").error?.code??null')};
   if(name==='comparison'){
    const text=await js('document.body.textContent');for(const n of ['118','161','281','43'])assert(text.includes(n));
   }else{
    const timeline=await(await fetch('http://127.0.0.1:8820/vision/data.json')).json();assert.equal(timeline.frames.length,300);
    assert.equal(await js('document.getElementById("vision-error").hidden'),true);
    const indices=[0,11,65,144,197,232,299];
    for(const n of indices){
     await js(`new Promise(resolve=>{const v=document.querySelector('video');v.addEventListener('seeked',()=>requestAnimationFrame(()=>resolve(true)),{once:true});v.currentTime=${(n+.1)/25}})`);
     const shown=await js('({ball:document.getElementById("vision-ball").textContent,owner:document.getElementById("vision-owner").textContent,coverage:document.getElementById("vision-control-coverage").textContent})');
     const frame=timeline.frames[n];assert.equal(shown.ball,frame.ball?'رُصدت':'غير معروف');assert.equal(shown.owner,frame.possession.track_id?`معرّف ${frame.possession.track_id}`:'—');assert.equal(shown.coverage,`${(100*frame.possession.control_coverage).toFixed(1)}%`);
    }
    result.timeline_frames=300;result.synchronized_seeks=indices;
   }
   const shot=await rpc('Page.captureScreenshot',{format:'png'});await fs.writeFile(path.join(root,`review187/${name}_browser.png`),Buffer.from(shot.data,'base64'));
  }
  await fs.writeFile(path.join(root,'browser_verification_019.json'),JSON.stringify(result,null,2));console.log(JSON.stringify(result));
  await rpc('Browser.close').catch(()=>{});
 }catch(error){await fs.writeFile(path.join(root,'browser_error_019.json'),JSON.stringify({error:String(error),...result},null,2));throw error;}
 finally{ws?.close();if(child.exitCode===null)child.kill();}
})().catch(error=>{console.error(error);process.exitCode=1;});
