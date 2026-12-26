"use strict";
const el=id=>document.getElementById(id);
let token=sessionStorage.getItem("task-token")||"";
let filter="open", tasks=[], zone="Asia/Kolkata", listener="off";
let version="", pollBusy=false, generation=0, lastPoll=0, source=null, reviewId=null, reviewsKey="";
const msg=text=>{el("message").textContent=text;};
async function api(path,body){
  const res=await fetch(path,{method:body===undefined?"GET":"POST",headers:{"Authorization":"Bearer "+token,"Content-Type":"application/json"},body:body===undefined?undefined:JSON.stringify(body),cache:"no-store"});
  const data=await res.json();
  if(!res.ok)throw new Error(data.error||"Request failed");
  return data;
}
function resetReview(){
  reviewId=null;el("addTask").textContent="Add task";el("cancelReview").hidden=true;
}
function setDue(value){
  el("due").dataset.original=value||"";
  el("due").value=value?new Intl.DateTimeFormat("sv-SE",{timeZone:zone,year:"numeric",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",hourCycle:"h23"}).format(new Date(value)).replace(" ","T"):"";
}
function renderReviews(items){
  const key=JSON.stringify(items);if(key===reviewsKey)return;reviewsKey=key;
  const root=el("reviewItems");root.replaceChildren();
  el("reviewPanel").hidden=!items.length;el("reviewCount").textContent=String(items.length)+" pending";
  for(const r of items){
    const row=document.createElement("article"),info=document.createElement("div"),title=document.createElement("strong"),reason=document.createElement("p"),raw=document.createElement("p"),actions=document.createElement("div");
    title.textContent=r.title;reason.className="muted";reason.textContent=r.reason+" · "+dateText(r.due);
    raw.className="draft-text";raw.textContent="Heard: "+r.source;
    info.append(title,reason,raw);actions.className="task-actions";
    actions.append(action("Review and add",()=>{
      reviewId=r.id;source=r.source;el("title").value=r.title;el("priority").value=r.priority;setDue(r.due);
      el("phrase").value=r.source;el("addTask").textContent="Approve task";el("cancelReview").hidden=false;
      el("taskForm").scrollIntoView({behavior:"smooth",block:"center"});el("title").focus();
      msg("Correct the title and deadline if needed, then approve. No task has been created yet.");
    }),action("Discard",async()=>{
      if(!confirm("Discard this uncertain transcription?"))return;
      await api("/api/reviews/"+r.id,{operation:"discard"});
      if(reviewId===r.id){resetReview();el("taskForm").reset();source=null;}
      await refresh(true);
    },"secondary danger"));
    row.className="review-row";row.append(info,actions);root.append(row);
  }
}
function showLogin(){
  el("login").hidden=false;el("workspace").hidden=true;el("logout").hidden=true;
  resetReview();reviewsKey="";el("reviewItems").replaceChildren();el("reviewPanel").hidden=true;el("voiceText").textContent="";el("draftText").textContent="";el("draftBox").hidden=true;el("learnForm").reset();el("learnedRules").replaceChildren();el("learning").open=false;el("learnCount").textContent="";el("tasks").replaceChildren();tasks=[];version="";
}
function showWorkspace(){el("login").hidden=true;el("workspace").hidden=false;el("logout").hidden=false;}
function dateText(value){return value?new Intl.DateTimeFormat("en-IN",{timeZone:zone,dateStyle:"medium",timeStyle:"short"}).format(new Date(value)):"No deadline";}
function dayKey(d){return new Intl.DateTimeFormat("en-CA",{timeZone:zone,year:"numeric",month:"2-digit",day:"2-digit"}).format(d);}
function action(label,fn,cls="secondary"){
  const b=document.createElement("button");b.textContent=label;b.className=cls;
  b.onclick=async()=>{b.disabled=true;try{await fn();}catch(e){msg(e.message);}finally{b.disabled=false;}};
  return b;
}
function renderCorrections(rules){
  const root=el("learnedRules");root.replaceChildren();
  el("learnCount").textContent=rules.length?"· "+rules.length+" learned":"";
  if(!rules.length){const p=document.createElement("p");p.className="muted";p.textContent="No learned corrections yet.";root.append(p);}
  for(const rule of rules){
    const row=document.createElement("div"),text=document.createElement("span");
    row.className="correction-row";text.textContent=rule.heard+" → "+rule.intended;
    row.append(text,action("Forget",async()=>{
      const {corrections}=await api("/api/corrections",{operation:"forget",heard:rule.heard});
      renderCorrections(corrections);msg("Correction removed.");
    }));root.append(row);
  }
}
async function loadCorrections(){
  if(!token)return;
  const g=generation;const {corrections}=await api("/api/corrections");
  if(g===generation&&token)renderCorrections(corrections);
}
function teachEdit(t,newTitle){
  if(!t.source)return;
  const a=t.title.trim().split(/\s+/),b=newTitle.trim().split(/\s+/);
  let start=0,end=0;
  while(start<Math.min(a.length,b.length)&&a[start].toLowerCase()===b[start].toLowerCase())start++;
  while(end<Math.min(a.length,b.length)-start&&a[a.length-1-end].toLowerCase()===b[b.length-1-end].toLowerCase())end++;
  const from=a.slice(start,a.length-end),to=b.slice(start,b.length-end);
  if(!from.length||!to.length||from.length>8||to.length>8)return;
  const heard=from.join(" "),intended=to.join(" ");
  if(heard.length>120||intended.length>120||!t.source.toLowerCase().includes(heard.toLowerCase()))return;
  el("heard").value=heard;el("intended").value=intended;el("learning").open=true;
  msg("Review the suggested speech correction and select Learn correction if EDITH misheard you.");
  el("learning").scrollIntoView({behavior:"smooth",block:"nearest"});
}
async function change(t,data){await api("/api/tasks/"+t.id,{...data,revision:t.revision});await refresh(true);}
function render(){
  const root=el("tasks"), n=new Date(), today=dayKey(n);
  const active=tasks.filter(t=>!t.deleted), open=active.filter(t=>t.status==="open");
  const isToday=t=>!!t.due&&dayKey(new Date(t.due))===today;
  const isLate=t=>!!t.due&&new Date(t.due)<n;
  el("openCount").textContent=open.length;
  el("todayCount").textContent=open.filter(isToday).length;
  el("overdueCount").textContent=open.filter(isLate).length;
  el("doneCount").textContent=active.length-open.length;
  el("workspaceDate").textContent=new Intl.DateTimeFormat("en-IN",{timeZone:zone,dateStyle:"full"}).format(n);
  const visible=(filter==="done"?active.filter(t=>t.status==="done"):open.filter(t=>filter==="today"?isToday(t):filter==="overdue"?isLate(t):true))
      .sort((a,b)=>(a.due?new Date(a.due).getTime():Infinity)-(b.due?new Date(b.due).getTime():Infinity)||b.updated.localeCompare(a.updated));
  root.replaceChildren();
  if(!visible.length){const p=document.createElement("p");p.className="empty";p.textContent="No "+(filter==="done"?"completed":filter==="today"?"tasks due today":filter==="overdue"?"overdue":"open")+" tasks.";root.append(p);}
  for(const t of visible){
    const a=document.createElement("article"), card=document.createElement("div"), title=document.createElement("div"), detail=document.createElement("p");
    title.className="task-title";title.textContent=t.title;detail.className="task-info"+(t.status==="open"&&isLate(t)?" overdue":"");
    detail.textContent=dateText(t.due)+" · "+t.priority+(t.status==="open"&&isLate(t)?" · Overdue":"");
    card.append(title,detail);
    if(t.source){const d=document.createElement("details"),sum=document.createElement("summary"),p=document.createElement("p");d.className="help";sum.textContent="Source phrase";p.textContent=t.source;d.append(sum,p);card.append(d);}
    const buttons=document.createElement("div");buttons.className="task-actions";
    buttons.append(action(t.status==="done"?"Reopen":"Complete",()=>change(t,{status:t.status==="done"?"open":"done"}),t.status==="done"?"secondary":""),
      action("Edit",async()=>{
        const title=prompt("Task title",t.title);if(title===null||!title.trim())return;
        const due=prompt("Deadline in ISO format (blank clears)",t.due||"");if(due!==null){await change(t,{title:title.trim(),due:due||null});teachEdit(t,title.trim());}
      }),action("Delete",async()=>{if(confirm("Delete this task?"))await change(t,{deleted:true});},"secondary danger"));
    a.append(card,buttons);root.append(a);
  }
}
function renderVoice(d){
  const live=["listening","starting"].includes(listener);
  el("voiceDetails").hidden=!d||!live;
  const armed=live&&d?.armed;
  if(d?.pause_seconds!=null&&!el("pauseSeconds").disabled)el("pauseSeconds").value=String(d.pause_seconds);
  el("listener").textContent=listener==="off"?"Offline":listener==="starting"?"Starting":listener==="listening"?(armed?"COMMAND":"Wake mode"):listener;
  el("listener").className="status "+(live?"live":listener.startsWith("error")?"error":"");
  el("listen").textContent=live?"Stop listening":"Enable listening";
  el("coreOrbit").classList.toggle("active",live);
  el("coreOrbit").classList.toggle("armed",!!armed);
  el("activity").textContent=!live?"Microphone off":listener==="starting"?"Starting voice engine":armed?(d?.activity==="transcribing command"?"Recognizing your full command":d?.activity==="capturing command"?"Capturing your task":d?.activity==="waiting for sentence end"?"Waiting for you to finish":"Speak your task"):d?.activity==="checking keyword"?"Checking wake word":"Waiting for “NEX”";
  el("profileStatus").textContent=armed?(d.activity==="transcribing command"?"Offline recognition · please wait":d.activity==="capturing command"?"Keep speaking · no short capture limit":d.activity==="waiting for sentence end"?"Pausing · continue speaking if needed":Math.ceil(d.wake_remaining)+" s to begin speaking"):"Say “NEXT” to activate NEX.";
  if(!live||!d){el("voiceText").textContent="";el("voiceText").hidden=true;el("draftBox").hidden=true;el("draftText").textContent="";return;}
  el("draftBox").hidden=!armed||!d.draft;el("draftText").textContent=armed?d.draft||"":"";
  const peak=d.peak_dbfs,stale=d.seconds_since_audio!==null&&d.seconds_since_audio>3;
  el("micStatus").textContent=(d.device||"Microphone opening")+" · "+(stale?"Audio stalled":peak===null?"Waiting for audio":peak+" dBFS");
  el("micMeter").value=typeof peak==="number"&&!stale?Math.max(0,Math.min(100,(peak+60)*100/60)):0;
  el("voiceCounts").textContent="Wake words "+d.wake_hits+" · Ignored "+d.ignored+" · Review "+(d.reviewed||0)+" · Saved "+d.created+" · Deduplicated "+d.duplicates+" · Dropped "+d.dropped_blocks;
  const last=d.last;
  el("voiceDecision").textContent=last?last.decision:"Say NEXT, followed by your task";
  el("voiceScore").textContent=last?.detail?last.detail:last?.title?last.title+" · "+dateText(last.due):armed?"Voice command window active":"Trained NEX · local speech learning";
  el("voiceText").hidden=!last?.command;
  el("voiceText").textContent=last?.command?"Command: "+last.command+(last.raw_command&&last.raw_command!==last.command?"\nOriginally heard: "+last.raw_command:""):"";
  el("decodeStats").textContent=Number(d.decoded_seconds||0).toFixed(1)+" s / "+Number(d.audio_seconds||0).toFixed(1)+" s";
  el("vadStatus").textContent=(d.wake_backend||"Wake engine loading")+" · "+(d.asr_backend||"Speech engine loading")+(d.asr_language?" · "+d.asr_language:"")+" · Last recognition "+(d.processing_ms||0)+" ms";
  const lag=d.wake_delay_ms==null?"Keyword delay: not measured":"Estimated keyword detection delay: "+d.wake_delay_ms+" ms";
  const distance=d.wake_threshold==null?"":(" · Classifier score "+(d.wake_score==null?"—":d.wake_score)+" / threshold "+Number(d.wake_threshold).toFixed(4));
  el("wakeTiming").textContent=lag+distance;
  el("wakeWarning").textContent=d.wake_warning||"";
  el("wakeWarning").hidden=!d.wake_warning;
}
async function refresh(force=false){
  if(!token)return;
  const g=generation,current=token;
  const params=new URLSearchParams({version:force?"":version});
  const key="task-event-cursor";
  const cursorRaw=localStorage.getItem(key);
  if(cursorRaw!==null)params.set("after",cursorRaw);
  const data=await api("/api/dashboard?"+params.toString());
  if(g!==generation||token!==current)return; // never reopen after lock
  listener=data.listener;zone=data.timezone;
  if(cursorRaw===null)localStorage.setItem(key,String(data.latest_event));
  for(const event of data.events){
    if("Notification" in window&&Notification.permission==="granted"){
      try{new Notification("EDITH · Task reminder",{body:event.title});}catch(e){msg("Reminder: "+event.title);}
    }else msg("Reminder: "+event.title);
    localStorage.setItem(key,String(event.id));
  }
  if(Array.isArray(data.tasks)){tasks=data.tasks;version=data.version;render();}
  else{ // Keep overdue counters current without rebuilding DOM each poll.
    const n=new Date(),open=tasks.filter(t=>!t.deleted&&t.status==="open");
    el("overdueCount").textContent=open.filter(t=>t.due&&new Date(t.due)<n).length;
    el("todayCount").textContent=open.filter(t=>t.due&&dayKey(new Date(t.due))===dayKey(n)).length;
    if((filter==="today"||filter==="overdue")&&Date.now()-(refresh.lastFilterRender||0)>30000){render();refresh.lastFilterRender=Date.now();}
  }
  renderReviews(data.reviews||[]);renderVoice(data.voice_diagnostics);showWorkspace();
}
async function poll(){
  if(!token||pollBusy||el("workspace").hidden)return;
  pollBusy=true;
  try{await refresh();}catch(e){msg(e.message);}finally{pollBusy=false;}
}
el("loginForm").onsubmit=async e=>{
  e.preventDefault();token=el("token").value.trim();generation++;version="";
  try{await refresh(true);sessionStorage.setItem("task-token",token);el("token").value="";msg("");}
  catch(err){token="";generation++;showLogin();msg(err.message);}
};
el("logout").onclick=()=>{generation++;token="";sessionStorage.removeItem("task-token");source=null;el("taskForm").reset();el("phrase").value="";showLogin();msg("Workspace locked.");};
el("pauseSeconds").onchange=async()=>{
  const select=el("pauseSeconds");select.disabled=true;
  try{await api("/api/voice-settings",{pause_seconds:Number(select.value)});msg("Sentence pause duration updated for your next command.");}
  catch(e){msg(e.message);}
  finally{select.disabled=false;await refresh().catch(e=>msg(e.message));}
};
el("learning").ontoggle=()=>{if(el("learning").open)loadCorrections().catch(e=>msg(e.message));};
el("learnForm").onsubmit=async e=>{
  e.preventDefault();
  const g=generation;
  try{
    const {corrections}=await api("/api/corrections",{heard:el("heard").value,intended:el("intended").value});
    if(g!==generation)return;
    renderCorrections(corrections);el("learnForm").reset();msg("EDITH learned this correction for future voice tasks.");
  }catch(err){msg(err.message);}
};
el("capture").onsubmit=async e=>{
  e.preventDefault();
  try{
    const {task}=await api("/api/interpret",{text:el("phrase").value});
    resetReview();
    if(!task){source=null;return msg("No clear task detected. Add it manually if needed.");}
    el("title").value=task.title;el("priority").value=task.priority;source=task.source;
    el("due").dataset.original=task.due||"";
    if(task.due){const d=new Date(task.due);el("due").value=new Intl.DateTimeFormat("sv-SE",{timeZone:zone,year:"numeric",month:"2-digit",day:"2-digit",hour:"2-digit",minute:"2-digit",hourCycle:"h23"}).format(d).replace(" ","T");}
    else el("due").value="";
    msg("Review the extracted task and select Add task.");
  }catch(err){msg(err.message);}
};
el("due").oninput=()=>{delete el("due").dataset.original;};
el("taskForm").onsubmit=async e=>{
  e.preventDefault();
  try{
    const body={title:el("title").value,due:el("due").dataset.original||el("due").value||null,priority:el("priority").value,source};
    if(reviewId){body.operation="approve";await api("/api/reviews/"+reviewId,body);}
    else await api("/api/tasks",body);
    resetReview();
    el("taskForm").reset();delete el("due").dataset.original;source=null;msg("Task added.");await refresh(true);
  }catch(err){msg(err.message);}
};
el("cancelReview").onclick=()=>{resetReview();el("taskForm").reset();delete el("due").dataset.original;source=null;el("phrase").value="";msg("Review kept in inbox.");};
el("listen").onclick=async()=>{
  el("listen").disabled=true;try{await api("/api/listener",{enabled:!["listening","starting"].includes(listener)});await refresh();}
  catch(e){msg(e.message);}finally{el("listen").disabled=false;}
};
el("notify").onclick=async()=>{
  if(!("Notification"in window))return msg("Browser notifications unavailable.");
  try{const p=await Notification.requestPermission();msg(p==="granted"?"Browser notifications enabled. Keep this dashboard open.":"Notification permission was not granted.");}
  catch(e){msg(e.message);}
};
document.querySelectorAll("[data-filter]").forEach(b=>b.onclick=()=>{
  filter=b.dataset.filter;document.querySelectorAll("[data-filter]").forEach(x=>x.setAttribute("aria-pressed",String(x===b)));render();
});
showLogin();
if(token)refresh(true).catch(()=>{token="";sessionStorage.removeItem("task-token");showLogin();});
setInterval(()=>{
  const interval=document.hidden?15000:["starting","listening"].includes(listener)?500:15000;
  if(Date.now()-lastPoll>=interval){lastPoll=Date.now();poll();}
},500);
document.addEventListener("visibilitychange",()=>{if(!document.hidden)poll();});
