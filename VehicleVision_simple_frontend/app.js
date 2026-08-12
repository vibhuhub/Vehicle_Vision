(() => {
  "use strict";

  // ============================================================
  // VehicleVision - simple 2 page frontend
  // Dashboard + History only.
  // IMPORTANT: no ByteTrack or track_id dependency anywhere.
  // ============================================================

  const API = "http://127.0.0.1:8000";
  const TOKEN_KEY = "vehiclevision_access_token";

  const state = {
    page: "dashboard",
    token: localStorage.getItem(TOKEN_KEY) || "",
    stats: {},
    latest: {},
    processing: {},
    source: {},
    events: [],
    uploads: [],
    timer: null,
    videoTimer: null,
    videoUrl: null,
    historySearch: "",
    historyRange: "all",
    historyEvent: "all",
    busy: false,
  };

  const css = `
    :root{
      --bg:#070a0f;--panel:#10151d;--panel2:#151b24;--border:#242c38;
      --text:#f4f7fb;--muted:#8a94a5;--good:#49d69a;--bad:#ff6b76;
      --accent:#76a9ff;--shadow:0 18px 45px rgba(0,0,0,.28);
      font-family:Inter,system-ui,-apple-system,"Segoe UI",sans-serif
    }
    *{box-sizing:border-box}html,body{margin:0;min-height:100%;background:var(--bg);color:var(--text)}
    button,input,select{font:inherit}button{cursor:pointer}img{display:block;max-width:100%}
    .top{height:66px;display:flex;align-items:center;justify-content:space-between;padding:0 24px;border-bottom:1px solid var(--border);background:#090d13;position:sticky;top:0;z-index:10}
    .brand{font-weight:800;letter-spacing:.4px;display:flex;align-items:center;gap:10px}.logo{width:32px;height:32px;border:1px solid #354153;border-radius:9px;display:grid;place-items:center}
    .status{display:flex;gap:8px;align-items:center;color:var(--muted);font-size:12px}.dot{width:9px;height:9px;border-radius:50%;background:#596273}.dot.on{background:var(--good)}
    .layout{display:grid;grid-template-columns:180px 1fr;min-height:calc(100vh - 66px)}.side{border-right:1px solid var(--border);padding:20px 14px;background:#0a0e14}
    .nav{width:100%;border:0;background:transparent;color:var(--muted);padding:11px 13px;border-radius:9px;text-align:left;font-weight:700;margin-bottom:7px}.nav:hover,.nav.active{background:#17202c;color:white}
    main{padding:24px;min-width:0}.head{display:flex;justify-content:space-between;align-items:end;gap:12px;margin-bottom:20px}.head h1{margin:0 0 5px;font-size:24px}.head p{margin:0;color:var(--muted);font-size:13px}
    .stats{display:grid;grid-template-columns:repeat(3,1fr);gap:13px;margin-bottom:15px}.stat,.card{background:var(--panel);border:1px solid var(--border);border-radius:13px;box-shadow:var(--shadow)}
    .stat{padding:16px}.stat small{color:var(--muted);font-size:11px;text-transform:uppercase;letter-spacing:.8px}.stat strong{display:block;font-size:28px;margin-top:6px}
    .grid{display:grid;grid-template-columns:minmax(0,1.65fr) minmax(300px,.8fr);gap:15px}.card{overflow:hidden}.cardhead{display:flex;justify-content:space-between;align-items:center;padding:14px 16px;border-bottom:1px solid var(--border)}.cardhead h2{font-size:14px;margin:0}.body{padding:16px}
    .video{aspect-ratio:16/9;background:#020407;display:grid;place-items:center;position:relative;overflow:hidden}.video img{width:100%;height:100%;object-fit:contain}.videoempty{color:#596273;text-align:center;font-size:12px}.tag{position:absolute;left:11px;top:11px;background:rgba(0,0,0,.65);border:1px solid rgba(255,255,255,.08);border-radius:7px;padding:5px 8px;font-size:10px}
    .controls{display:flex;gap:8px;align-items:center;flex-wrap:wrap}.btn{border:1px solid #303a49;background:#18202b;color:white;padding:8px 12px;border-radius:8px;font-size:12px;font-weight:700}.btn:hover{background:#202a38}.btn.primary{background:#eef3fa;color:#08101a;border-color:#eef3fa}.btn.danger{color:#ff9ba3;border-color:rgba(255,107,118,.35);background:rgba(255,107,118,.06)}.btn:disabled{opacity:.45;cursor:not-allowed}.action{margin-left:auto;color:var(--muted);font-size:11px}.action.good{color:var(--good)}.action.bad{color:var(--bad)}
    .fields{display:grid;grid-template-columns:1fr 1fr;gap:10px}.field{background:var(--panel2);border:1px solid #202936;border-radius:9px;padding:10px}.field.full{grid-column:1/-1}.field span{display:block;color:var(--muted);font-size:10px;margin-bottom:4px}.field strong{font-size:14px}.plate{letter-spacing:1px}.badge{display:inline-flex;padding:4px 8px;border-radius:999px;border:1px solid #354051;background:#141b25;font-size:10px;font-weight:800}.badge.in{color:#7ce7b6;border-color:rgba(73,214,154,.35)}.badge.out{color:#ff929a;border-color:rgba(255,107,118,.35)}.badge.ev{color:#a8c8ff;border-color:rgba(118,169,255,.35)}
    details{border-top:1px solid var(--border)}details summary{padding:13px 16px;cursor:pointer;color:#c9d0da;font-size:12px;font-weight:700}.sourcebody{padding:0 16px 16px}.tabs{display:flex;gap:7px;margin-bottom:10px}.tab{border:1px solid #2b3543;background:#111720;color:var(--muted);padding:7px 10px;border-radius:7px;font-size:11px;font-weight:700}.tab.active{color:white;background:#1d2734}.input,.select{width:100%;border:1px solid #293342;background:#0b1017;color:white;border-radius:8px;padding:8px 9px;outline:none}.formrow{display:grid;grid-template-columns:1fr auto;gap:8px}.formstack{display:grid;gap:8px}.uploads{max-height:160px;overflow:auto;margin-top:9px;border:1px solid #222b38;border-radius:8px}.uploadrow{display:flex;justify-content:space-between;gap:10px;align-items:center;padding:8px 9px;border-bottom:1px solid #202936;font-size:11px}.uploadrow:last-child{border-bottom:0}.uploadrow small{display:block;color:var(--muted);margin-top:2px}.meta{display:flex;gap:14px;flex-wrap:wrap;color:var(--muted);font-size:10px;margin-top:10px}
    .toolbar{display:grid;grid-template-columns:minmax(220px,1fr) 170px 150px auto;gap:9px;margin-bottom:12px}.tablewrap{overflow:auto;max-height:calc(100vh - 235px)}table{width:100%;border-collapse:collapse;min-width:790px;font-size:12px}th{position:sticky;top:0;background:#111720;color:#8f99a9;text-align:left;padding:11px 12px;border-bottom:1px solid var(--border);font-size:10px;text-transform:uppercase;letter-spacing:.6px}td{padding:11px 12px;border-bottom:1px solid #1d2531}.empty{text-align:center;color:var(--muted);padding:30px!important}.link{border:0;background:transparent;color:#9abaff;font-weight:700;font-size:11px;padding:0}
    .modalbg{position:fixed;inset:0;background:rgba(0,0,0,.74);display:grid;place-items:center;padding:20px;z-index:100;backdrop-filter:blur(6px)}.modal{width:min(450px,100%);background:#10151d;border:1px solid #2a3442;border-radius:14px;box-shadow:0 30px 90px rgba(0,0,0,.55)}.modalhead{padding:17px 19px;border-bottom:1px solid var(--border)}.modalhead h2{margin:0 0 5px;font-size:18px}.modalhead p{margin:0;color:var(--muted);font-size:12px}.modalbody{padding:19px}.label{font-size:10px;color:var(--muted)}.label .input{margin-top:5px}.modalactions{display:flex;justify-content:flex-end;gap:8px;margin-top:14px}.detail{display:grid;grid-template-columns:1fr 1fr;gap:8px}.detail div{padding:9px;background:#151b24;border:1px solid #222c38;border-radius:8px}.detail span{display:block;color:var(--muted);font-size:9px;margin-bottom:4px}.evidence{margin-top:12px;padding:14px;background:#05070a;border-radius:9px;text-align:center;color:var(--muted);font-size:11px;word-break:break-all}
    .toast{position:fixed;right:18px;bottom:18px;z-index:200;max-width:420px;background:#151b24;border:1px solid #303a49;border-radius:9px;padding:11px 13px;font-size:11px;box-shadow:var(--shadow)}.toast.good{border-color:rgba(73,214,154,.35)}.toast.bad{border-color:rgba(255,107,118,.4)}
    @media(max-width:950px){.layout{grid-template-columns:1fr}.side{display:none}.grid{grid-template-columns:1fr}.toolbar{grid-template-columns:1fr 1fr}}
    @media(max-width:620px){main{padding:15px}.top{padding:0 14px}.stats{gap:7px}.stat{padding:12px}.stat strong{font-size:22px}.fields{grid-template-columns:1fr}.field.full{grid-column:auto}.toolbar{grid-template-columns:1fr}.formrow{grid-template-columns:1fr}}
  `;
  const style = document.createElement("style"); style.textContent = css; document.head.appendChild(style);

  const $ = id => document.getElementById(id);
  const rec = v => v && typeof v === "object" && !Array.isArray(v) ? v : {};
  const first = (...v) => v.find(x => x !== undefined && x !== null && x !== "") ?? null;
  const num = (v,d=0) => Number.isFinite(Number(v)) ? Number(v) : d;
  const bool = v => typeof v === "boolean" ? v : ["true","1","yes","running","inside","loaded","ready"].includes(String(v??"").toLowerCase());
  const esc = v => String(v??"").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;").replaceAll('"',"&quot;").replaceAll("'","&#039;");
  const title = v => { const s=String(v??"").trim(); return s ? s.replaceAll("_"," ").toLowerCase().replace(/\b\w/g,c=>c.toUpperCase()) : "—"; };
  const pct = v => { if(v===null||v===undefined||v==="") return "—"; let n=Number(v); if(!Number.isFinite(n)) return "—"; if(n<=1)n*=100; return `${n.toFixed(1)}%`; };
  const arrayOf = d => Array.isArray(d)?d:(Array.isArray(d?.events)?d.events:Array.isArray(d?.items)?d.items:Array.isArray(d?.uploads)?d.uploads:Array.isArray(d?.data)?d.data:[]);
  const setText = (id,v) => { const e=$(id); if(e)e.textContent=String(v??"—"); };

  function dateTime(v){
    if(v===null||v===undefined||v==="") return "—";
    let d; const n=Number(v);
    if(Number.isFinite(n)){ d=new Date((n<1e10?n*1000:n)); } else d=new Date(v);
    return Number.isNaN(d.getTime())?String(v):d.toLocaleString();
  }
  function eventDate(e){ const v=first(e.created_at,e.timestamp,e.event_at); if(v===null)return null; const n=Number(v); const d=Number.isFinite(n)?new Date(n<1e10?n*1000:n):new Date(v); return Number.isNaN(d.getTime())?null:d; }
  function toast(msg,kind=""){ document.querySelector(".toast")?.remove(); const d=document.createElement("div"); d.className=`toast ${kind}`; d.textContent=msg; document.body.appendChild(d); setTimeout(()=>d.remove(),3000); }

  async function api(path, options={}){
    const h=new Headers(options.headers||{}); if(state.token)h.set("Authorization",`Bearer ${state.token}`);
    if(options.body && !(options.body instanceof FormData) && !h.has("Content-Type"))h.set("Content-Type","application/json");
    const r=await fetch(API+path,{...options,headers:h});
    let d=null; const ct=r.headers.get("content-type")||""; d=ct.includes("application/json")?await r.json().catch(()=>null):await r.text().catch(()=>"");
    if(r.status===401){ state.token=""; localStorage.removeItem(TOKEN_KEY); stopTimers(); render(); throw new Error("Session expired. Sign in again."); }
    if(!r.ok){ const o=rec(d),q=rec(o.detail); throw new Error(String(first(q.message,o.message,o.detail,`Request failed (${r.status})`))); }
    return d;
  }

  function normalizeStats(raw){
    const r=rec(raw), s=rec(first(r.statistics,r.overview,r.stats,raw));
    const tin=num(first(s.total_in,s.total_in_events,s.in_count,s.entries,rec(s.events).total_in_events));
    const tout=num(first(s.total_out,s.total_out_events,s.out_count,s.exits,rec(s.events).total_out_events));
    const inside=num(first(s.vehicles_inside,s.inside,s.inside_count,s.current_inside,rec(s.vehicles).vehicles_inside,Math.max(0,tin-tout)));
    return {tin,tout,inside};
  }
  function normalizeLatest(raw){
    const r=rec(raw), l=rec(first(r.latest_result,r.latest_recognition,r.latest,rec(r.statistics).latest_result,raw)), ev=rec(first(l.event,l.gate_event,r.latest_event,{}));
    const vt=l.vehicle_type;
    const vehicleClass=first(l.class_name,l.vehicle_class,l.detected_class,l.object_class,!/^(ev|ice|electric|hybrid|phev|petrol|diesel)$/i.test(String(vt||""))?vt:null,ev.vehicle_class,"—");
    let evStatus=first(l.ev_status,l.ev_type,l.powertrain,l.fuel_type,l.electric_type,ev.ev_status,ev.ev_type,ev.powertrain);
    if(evStatus===null && l.is_ev!==undefined)evStatus=bool(l.is_ev)?"EV":"ICE";
    if(evStatus===null && /^(ev|ice|electric|hybrid|phev|petrol|diesel)$/i.test(String(vt||"")))evStatus=vt;
    return {
      plate:first(l.plate,l.plate_text,l.recognized_text,l.consensus_text,ev.plate,"—"),
      vehicleClass, evStatus:evStatus||"—",
      color:first(l.color,l.colour,l.vehicle_color,l.vehicle_colour,ev.color,ev.colour,"—"),
      direction:first(ev.event_type,l.event_type,l.direction,r.event_type,"—"),
      confidence:first(l.consensus_confidence,l.ocr_confidence,l.confidence,l.vehicle_confidence)
    };
  }
  function normalizeEvents(raw){
    return arrayOf(raw).map((e,i)=>{ const o=rec(e),vt=o.vehicle_type; return {...o,
      _id:first(o.event_id,o.id,`${i}-${o.plate||""}-${o.created_at||""}`),
      plate:first(o.plate,o.plate_text,o.recognized_text,"—"), event_type:first(o.event_type,o.direction,"—"),
      vehicleClass:first(o.vehicle_class,o.class_name,o.detected_class,!/^(ev|ice|electric|hybrid|phev|petrol|diesel)$/i.test(String(vt||""))?vt:null,"—"),
      evStatus:first(o.ev_status,o.ev_type,o.powertrain,o.fuel_type,o.is_ev!==undefined?(bool(o.is_ev)?"EV":"ICE"):null,/^(ev|ice|electric|hybrid|phev|petrol|diesel)$/i.test(String(vt||""))?vt:null,"—"),
      color:first(o.color,o.colour,o.vehicle_color,o.vehicle_colour,"—")}; });
  }

  async function login(user,pass){
    const d=await api("/api/auth/login",{method:"POST",body:JSON.stringify({username:user,password:pass})});
    const t=first(d?.access_token,d?.tokens?.access_token); if(!t)throw new Error("No access token returned.");
    state.token=String(t); localStorage.setItem(TOKEN_KEY,state.token); render(); await refreshAll();
  }

  async function refreshDashboard(){
    if(!state.token)return;
    const r=await Promise.allSettled([api("/api/statistics/overview"),api("/api/statistics/latest"),api("/api/processing/status"),api("/api/source/status")]);
    if(r[0].status==="fulfilled")state.stats=normalizeStats(r[0].value);
    if(r[1].status==="fulfilled")state.latest=normalizeLatest(r[1].value);
    if(r[2].status==="fulfilled")state.processing=rec(first(r[2].value?.processing,r[2].value?.status,r[2].value));
    if(r[3].status==="fulfilled")state.source=rec(first(r[3].value?.source,r[3].value?.status,r[3].value));
    updateDashboard();
  }
  async function refreshHistory(){ if(!state.token)return; try{ state.events=normalizeEvents(await api("/api/events?limit=100&offset=0&newest_first=true")); updateHistory(); }catch(e){console.warn(e);} }
  async function refreshUploads(){ if(!state.token)return; try{ state.uploads=arrayOf(await api("/api/uploads")); updateUploads(); }catch(e){console.warn(e);} }
  async function refreshAll(){ await Promise.allSettled([refreshDashboard(),refreshHistory(),refreshUploads()]); }

  async function refreshVideo(){
    if(!state.token||state.page!=="dashboard")return;
    try{
      const r=await fetch(`${API}/api/video/annotated?v=${Date.now()}`,{headers:{Authorization:`Bearer ${state.token}`},cache:"no-store"}); if(!r.ok)return;
      const b=await r.blob(); if(!b.size)return; const u=URL.createObjectURL(b),img=$("video-frame");
      if(img){img.src=u;img.style.display="block";$("video-empty").style.display="none";} if(state.videoUrl)URL.revokeObjectURL(state.videoUrl); state.videoUrl=u;
    }catch{}
  }

  async function action(label,fn){
    if(state.busy)return; state.busy=true; document.querySelectorAll("[data-action]").forEach(b=>b.disabled=true); setAction(label+"…","");
    try{ const d=await fn(); const m=String(first(d?.message,d?.detail?.message,`${label} completed.`)); setAction(m,"good");toast(m,"good");await refreshDashboard();return d; }
    catch(e){setAction(e.message,"bad");toast(e.message,"bad");throw e;}finally{state.busy=false;document.querySelectorAll("[data-action]").forEach(b=>b.disabled=false);}
  }
  function setAction(m,k){const e=$("action-status");if(e){e.textContent=m;e.className=`action ${k}`;}}
  async function initialize(){await action("Initializing",()=>api("/api/processing/initialize",{method:"POST"}));}
  async function start(){await action("Starting",async()=>{try{await api("/api/source/start",{method:"POST"});}catch{};if(!bool(first(state.processing.initialized,state.processing.models_initialized)))await api("/api/processing/initialize",{method:"POST"});return api("/api/processing/start",{method:"POST"});});}
  async function stop(){await action("Stopping",()=>api("/api/processing/stop",{method:"POST"}));}
  async function uploadVideo(){const f=$("video-file")?.files?.[0];if(!f)return toast("Choose a video first.","bad");const form=new FormData();form.append("file",f);await action("Uploading",()=>api("/api/uploads/video",{method:"POST",body:form}));await refreshUploads();}
  async function loadUpload(name){await action("Loading video",async()=>{const d=await api("/api/uploads/load",{method:"POST",body:JSON.stringify({filename:name})});await api("/api/source/start",{method:"POST"});return d;});}
  async function loadUsb(){const n=num($("usb-index")?.value,0);await action("Loading USB",async()=>{const d=await api("/api/live-sources/usb/load",{method:"POST",body:JSON.stringify({camera_index:n,backend:"DSHOW",probe_before_load:true})});await api("/api/source/start",{method:"POST"});return d;});}
  async function loadNet(kind){const url=$("stream-url")?.value.trim();if(!url)return toast("Enter stream URL.","bad");const body={url,username:$("stream-user")?.value.trim()||null,password:$("stream-pass")?.value||null,probe_before_load:false};await action(`Loading ${kind.toUpperCase()}`,async()=>{const d=await api(`/api/live-sources/${kind}/load`,{method:"POST",body:JSON.stringify(body)});await api("/api/source/start",{method:"POST"});return d;});}

  function shell(){return `
    <header class="top"><div class="brand"><div class="logo">◉</div>VehicleVision</div><div class="status"><span id="system-dot" class="dot"></span><span id="system-label">Backend</span>${state.token?'<button class="link" id="logout">Sign out</button>':''}</div></header>
    <div class="layout"><aside class="side"><button class="nav ${state.page==='dashboard'?'active':''}" data-page="dashboard">Dashboard</button><button class="nav ${state.page==='history'?'active':''}" data-page="history">History</button></aside><main id="page"></main></div>
    ${state.token?'':loginHtml()}`;}
  function loginHtml(){return `<div class="modalbg"><div class="modal"><div class="modalhead"><h2>VehicleVision</h2><p>Sign in to connect to the backend.</p></div><form class="modalbody" id="login-form"><div class="formstack"><label class="label">Username<input class="input" id="user" value="admin" autocomplete="username"></label><label class="label">Password<input class="input" id="pass" type="password" autocomplete="current-password"></label></div><div id="login-error" style="color:var(--bad);font-size:11px;margin-top:9px"></div><div class="modalactions"><button class="btn primary" type="submit">Sign in</button></div></form></div></div>`;}

  function render(){
    $("app").innerHTML=shell(); document.querySelectorAll("[data-page]").forEach(b=>b.onclick=()=>{state.page=b.dataset.page;render();});
    $("logout")?.addEventListener("click",()=>{state.token="";localStorage.removeItem(TOKEN_KEY);stopTimers();render();});
    $("login-form")?.addEventListener("submit",async e=>{e.preventDefault();try{await login($("user").value.trim(),$("pass").value);}catch(err){setText("login-error",err.message);}});
    if(state.token){state.page==="history"?renderHistory():renderDashboard();startTimers();refreshAll();}
  }

  function renderDashboard(){
    $("page").innerHTML=`
      <div class="head"><div><h1>Dashboard</h1><p>Live vehicle monitoring and recognition.</p></div><div id="last-update" class="status">Waiting for backend…</div></div>
      <div class="stats"><div class="stat"><small>IN</small><strong id="tin">0</strong></div><div class="stat"><small>OUT</small><strong id="tout">0</strong></div><div class="stat"><small>Inside</small><strong id="inside">0</strong></div></div>
      <div class="grid">
        <section class="card"><div class="cardhead"><h2>Camera / Video</h2><span class="badge" id="processing-badge">Stopped</span></div><div class="video"><div class="videoempty" id="video-empty">No annotated frame yet.<br>Load a source and start processing.</div><img id="video-frame" style="display:none" alt="Annotated vehicle video"><div class="tag" id="source-tag">No source</div></div>
          <div class="body"><div class="controls"><button class="btn" data-action id="init">Initialize</button><button class="btn primary" data-action id="start">Start</button><button class="btn danger" data-action id="stop">Stop</button><span class="action" id="action-status"></span></div></div>
          <details><summary>Change video source</summary><div class="sourcebody"><div class="tabs"><button class="tab active" data-tab="video">Video file</button><button class="tab" data-tab="usb">USB</button><button class="tab" data-tab="net">RTSP / HTTP</button></div>
            <div id="panel-video"><div class="formrow"><input class="input" type="file" id="video-file" accept="video/*"><button class="btn" data-action id="upload">Upload</button></div><div class="uploads" id="uploads"></div></div>
            <div id="panel-usb" style="display:none"><div class="formrow"><input class="input" id="usb-index" type="number" value="0" min="0"><button class="btn" data-action id="load-usb">Load USB</button></div></div>
            <div id="panel-net" style="display:none"><div class="formstack"><input class="input" id="stream-url" placeholder="rtsp://... or http://..."><div class="formrow"><input class="input" id="stream-user" placeholder="Username (optional)"><input class="input" id="stream-pass" type="password" placeholder="Password (optional)"></div><div class="controls"><button class="btn" data-action id="load-rtsp">Load RTSP</button><button class="btn" data-action id="load-http">Load HTTP</button></div></div></div>
            <div class="meta"><span>Source: <b id="source-name">—</b></span><span>Resolution: <b id="source-res">—</b></span><span>FPS: <b id="source-fps">—</b></span></div>
          </div></details>
        </section>
        <section class="card"><div class="cardhead"><h2>Latest Recognition</h2><span class="badge" id="latest-dir">—</span></div><div class="body"><div class="fields"><div class="field full"><span>NUMBER PLATE</span><strong class="plate" id="latest-plate">—</strong></div><div class="field"><span>VEHICLE</span><strong id="latest-class">—</strong></div><div class="field"><span>EV STATUS</span><strong id="latest-ev">—</strong></div><div class="field"><span>COLOUR</span><strong id="latest-color">—</strong></div><div class="field"><span>CONFIDENCE</span><strong id="latest-conf">—</strong></div></div></div></section>
      </div>`;
    $("init").onclick=()=>initialize().catch(()=>{});$("start").onclick=()=>start().catch(()=>{});$("stop").onclick=()=>stop().catch(()=>{});$("upload").onclick=()=>uploadVideo().catch(()=>{});$("load-usb").onclick=()=>loadUsb().catch(()=>{});$("load-rtsp").onclick=()=>loadNet("rtsp").catch(()=>{});$("load-http").onclick=()=>loadNet("http").catch(()=>{});
    document.querySelectorAll("[data-tab]").forEach(b=>b.onclick=()=>{document.querySelectorAll("[data-tab]").forEach(x=>x.classList.toggle("active",x===b));$("panel-video").style.display=b.dataset.tab==="video"?"":"none";$("panel-usb").style.display=b.dataset.tab==="usb"?"":"none";$("panel-net").style.display=b.dataset.tab==="net"?"":"none";});
    updateDashboard();updateUploads();refreshVideo();
  }

  function updateDashboard(){ if(state.page!=="dashboard")return; const s=state.stats,l=state.latest,p=state.processing,so=state.source;setText("tin",num(s.tin));setText("tout",num(s.tout));setText("inside",num(s.inside));setText("latest-plate",l.plate||"—");setText("latest-class",title(l.vehicleClass));setText("latest-ev",String(l.evStatus||"—").toUpperCase());setText("latest-color",title(l.color));setText("latest-conf",pct(l.confidence));
    const dir=String(l.direction||"—").toUpperCase(),de=$("latest-dir");if(de){de.textContent=dir;de.className=`badge ${dir==="IN"?"in":dir==="OUT"?"out":""}`;}
    const running=bool(first(p.running,p.processing_active,p.active,p.thread_alive)),init=bool(first(p.initialized,p.models_initialized,p.recognition_initialized)),pb=$("processing-badge");if(pb){pb.textContent=running?"Running":init?"Ready":"Stopped";pb.className=`badge ${running?"in":""}`;}
    const loaded=bool(first(so.loaded,so.source_loaded,so.connected,so.opened)),sn=String(first(so.source_name,so.source_uri_masked,so.name,"—")),st=String(first(so.source_type,so.type,"none"));setText("source-tag",loaded?`${title(st)} · ${sn}`:"No source");setText("source-name",sn);setText("source-res",first(so.width,so.height)!==null?`${num(so.width)} × ${num(so.height)}`:"—");setText("source-fps",first(so.fps,so.frame_rate,"—"));setText("last-update",`Updated ${new Date().toLocaleTimeString()}`);const dot=$("system-dot");if(dot)dot.className="dot on";setText("system-label",running?"Processing":"Connected"); }

  function updateUploads(){const box=$("uploads");if(!box)return;if(!state.uploads.length){box.innerHTML='<div class="uploadrow"><span style="color:var(--muted)">No uploaded videos.</span></div>';return;}box.innerHTML=state.uploads.map(o=>{o=rec(o);const f=String(first(o.filename,o.stored_filename,o.name,"")),name=String(first(o.original_filename,o.display_name,f));return `<div class="uploadrow"><div><strong>${esc(name)}</strong><small>${esc([o.width&&o.height?`${o.width}×${o.height}`:null,o.fps?`${o.fps} FPS`:null,o.size_mb?`${o.size_mb} MB`:null].filter(Boolean).join(" · ")||f)}</small></div><button class="btn" data-load="${esc(f)}">Load</button></div>`;}).join("");box.querySelectorAll("[data-load]").forEach(b=>b.onclick=()=>loadUpload(b.dataset.load).catch(()=>{}));}

  function filteredEvents(){const q=state.historySearch.trim().toLowerCase(),now=new Date(),today=new Date(now.getFullYear(),now.getMonth(),now.getDate());return state.events.filter(e=>{if(q&&!String(e.plate).toLowerCase().includes(q))return false;const t=String(e.event_type).toUpperCase();if(state.historyEvent!=="all"&&t!==state.historyEvent)return false;if(state.historyRange==="all")return true;const d=eventDate(e);if(!d)return true;if(state.historyRange==="today")return new Date(d.getFullYear(),d.getMonth(),d.getDate()).getTime()===today.getTime();if(state.historyRange==="7days"){const c=new Date(today);c.setDate(c.getDate()-6);return d>=c;}if(state.historyRange==="month")return d.getMonth()===now.getMonth()&&d.getFullYear()===now.getFullYear();return true;});}

  function renderHistory(){
    $("page").innerHTML=`<div class="head"><div><h1>History</h1><p>Stored IN / OUT vehicle records.</p></div><button class="btn" id="refresh-history">Refresh</button></div><div class="toolbar"><input class="input" id="history-search" placeholder="Search number plate…" value="${esc(state.historySearch)}"><select class="select" id="history-range"><option value="all">All dates</option><option value="today">Today</option><option value="7days">Last 7 days</option><option value="month">This month</option></select><select class="select" id="history-event"><option value="all">IN + OUT</option><option value="IN">IN only</option><option value="OUT">OUT only</option></select><span class="status" id="history-count"></span></div><section class="card"><div class="tablewrap"><table><thead><tr><th>Date / Time</th><th>Plate</th><th>Event</th><th>Vehicle</th><th>EV Status</th><th>Colour</th><th>Evidence</th></tr></thead><tbody id="history-body"></tbody></table></div></section>`;
    $("history-range").value=state.historyRange;$("history-event").value=state.historyEvent;$("history-search").oninput=e=>{state.historySearch=e.target.value;updateHistory();};$("history-range").onchange=e=>{state.historyRange=e.target.value;updateHistory();};$("history-event").onchange=e=>{state.historyEvent=e.target.value;updateHistory();};$("refresh-history").onclick=refreshHistory;updateHistory();
  }
  function updateHistory(){if(state.page!=="history")return;const body=$("history-body");if(!body)return;const rows=filteredEvents();setText("history-count",`${rows.length} record${rows.length===1?"":"s"}`);if(!rows.length){body.innerHTML='<tr><td class="empty" colspan="7">No matching events.</td></tr>';return;}body.innerHTML=rows.map(e=>{const d=String(e.event_type||"—").toUpperCase(),time=first(e.created_at,e.timestamp,e.event_at)!==null?dateTime(first(e.created_at,e.timestamp,e.event_at)):String(first(e.event_time_text,"—")),evidence=first(e.frame_path,e.annotated_frame_path,e.evidence_path,e.vehicle_crop_path,e.plate_crop_path);return `<tr><td>${esc(time)}</td><td><strong class="plate">${esc(e.plate)}</strong></td><td><span class="badge ${d==="IN"?"in":d==="OUT"?"out":""}">${esc(d)}</span></td><td>${esc(title(e.vehicleClass))}</td><td><span class="badge ${/ev|electric/i.test(String(e.evStatus))?"ev":""}">${esc(String(e.evStatus||"—").toUpperCase())}</span></td><td>${esc(title(e.color))}</td><td>${evidence?`<button class="link" data-detail="${esc(String(e._id))}">View</button>`:"—"}</td></tr>`;}).join("");body.querySelectorAll("[data-detail]").forEach(b=>b.onclick=()=>showEvent(rows.find(e=>String(e._id)===b.dataset.detail)));}
  function showEvent(e){if(!e)return;const path=first(e.frame_path,e.annotated_frame_path,e.evidence_path,e.vehicle_crop_path,e.plate_crop_path);const bg=document.createElement("div");bg.className="modalbg";bg.innerHTML=`<div class="modal"><div class="modalhead"><h2>${esc(e.plate)}</h2><p>Stored gate event details.</p></div><div class="modalbody"><div class="detail"><div><span>Event</span><b>${esc(String(e.event_type).toUpperCase())}</b></div><div><span>Date / Time</span><b>${esc(dateTime(first(e.created_at,e.timestamp,e.event_at)))}</b></div><div><span>Vehicle</span><b>${esc(title(e.vehicleClass))}</b></div><div><span>EV Status</span><b>${esc(String(e.evStatus).toUpperCase())}</b></div><div><span>Colour</span><b>${esc(title(e.color))}</b></div><div><span>Video Time</span><b>${esc(String(first(e.event_time_text,e.source_timestamp,"—")))}</b></div></div>${path?`<div class="evidence"><div style="margin-bottom:5px">Saved evidence path</div>${esc(path)}</div>`:""}<div class="modalactions"><button class="btn" id="close-detail">Close</button></div></div></div>`;document.body.appendChild(bg);$("close-detail").onclick=()=>bg.remove();bg.onclick=x=>{if(x.target===bg)bg.remove();};}

  function startTimers(){stopTimers();state.timer=setInterval(()=>{if(state.token){refreshDashboard();if(state.page==="history")refreshHistory();}},2500);state.videoTimer=setInterval(refreshVideo,700);}
  function stopTimers(){if(state.timer)clearInterval(state.timer);if(state.videoTimer)clearInterval(state.videoTimer);state.timer=null;state.videoTimer=null;}
  window.addEventListener("beforeunload",()=>{stopTimers();if(state.videoUrl)URL.revokeObjectURL(state.videoUrl);});

  render();
})();
