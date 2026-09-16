import React, {useEffect, useState} from "react";
import {createRoot} from "react-dom/client";
import {CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, YAxis} from "recharts";
import "./styles.css";

type RiskLevel = "LOW" | "MEDIUM" | "HIGH" | "CRITICAL";
type Alert = {alert_id:string; level:RiskLevel; message:string; acknowledged:boolean};
type Telemetry = {
  timestamp:string; mode:"SIMULATION"|"LIVE_CV"; scenario:string; speed_kmh:number;
  eye_state:string; ear:number|null; mouth_state:string; mar:number|null;
  perclos_60s:number; eye_closed_duration_ms:number; yawn_duration_ms:number; yawns_5m:number;
  look_away_duration_ms:number; head_down_duration_ms:number;
  neck_tilt_duration_ms:number; head_slump_duration_ms:number;
  head_pose:{yaw:number|null; pitch:number|null; roll:number|null};
  phone_detected:boolean; phone_duration_ms:number; fatigue_trend:number;
  fatigue_score:number; distraction_score:number; risk_score:number; risk_level:RiskLevel;
  primary_cause:string; confidence:number; fps:number; latency_ms:number; camera_status:string;
  phone_detector_status:string;
  active_alert:Alert|null;
};
type EventRow = {id:number; timestamp:string; event_type:string; duration_ms:number; speed_kmh:number; risk_score:number; risk_level:RiskLevel; feedback:string|null};
type SignalMetric = {label:string; value:string; detail?:string; tone?:string};

const scenarios = ["NORMAL","BLINK","DROWSY","YAWNING","LOOK_AWAY","PHONE_HIGHWAY","PHONE_PARKED","SUNGLASSES"];
const scenarioHelp:Record<string,string> = {
  NORMAL:"Attentive driver baseline",
  BLINK:"Natural 200 ms blink",
  DROWSY:"Prolonged eye closure",
  YAWNING:"Repeated yawning",
  LOOK_AWAY:"Sustained road distraction",
  PHONE_HIGHWAY:"Phone use at 80 km/h",
  PHONE_PARKED:"Phone use while parked",
  SUNGLASSES:"Eyes unavailable / UNKNOWN",
};

async function api<T>(path:string, options:RequestInit={}):Promise<T>{
  const response=await fetch(path,{headers:{"Content-Type":"application/json"},...options});
  if(!response.ok) throw new Error(`${response.status} ${response.statusText}`);
  return response.json();
}
const post=<T,>(path:string,body:object={})=>api<T>(path,{method:"POST",body:JSON.stringify(body)});
const angle=(value:number|null|undefined)=>value==null?"UNKNOWN":`${value.toFixed(1)}\u00B0`;

function App(){
  const [data,setData]=useState<Telemetry|null>(null);
  const [events,setEvents]=useState<EventRow[]>([]);
  const [history,setHistory]=useState<{time:string;trend:number}[]>([]);
  const [connected,setConnected]=useState(false);
  const [error,setError]=useState("");
  const [busy,setBusy]=useState(false);

  const loadEvents=async()=>{try{setEvents(await api<EventRow[]>("/api/events"))}catch(e){setError(String(e))}};
  useEffect(()=>{
    let disposed=false, socket:WebSocket, retry:number;
    const connect=()=>{
      try{
        const scheme=location.protocol==="https:"?"wss":"ws";
        socket=new WebSocket(`${scheme}://${location.host}/ws/telemetry`);
        socket.onopen=()=>setConnected(true);
        socket.onmessage=event=>{try{const next:Telemetry=JSON.parse(event.data);setData(next);setHistory(old=>[...old.slice(-89),{time:new Date(next.timestamp).toLocaleTimeString(),trend:next.fatigue_trend}])}catch{setError("Invalid telemetry payload")}};
        socket.onerror=()=>socket.close();
        socket.onclose=()=>{setConnected(false);if(!disposed)retry=window.setTimeout(connect,1000)};
      }catch{setConnected(false);if(!disposed)retry=window.setTimeout(connect,1000)}
    };
    connect(); loadEvents(); const refresh=window.setInterval(loadEvents,2500);
    return()=>{disposed=true;clearTimeout(retry);clearInterval(refresh);socket?.close()};
  },[]);

  const selectScenario=async(scenario:string)=>{setError("");try{await post("/api/control",{mode:"SIMULATION",scenario});setHistory([]);await loadEvents()}catch(e){setError(String(e))}};
  const changeMode=async(mode:"SIMULATION"|"LIVE_CV")=>{setError("");try{await post("/api/control",{mode})}catch(e){setError(`Camera/API: ${String(e)}`)}};
  const resetTrip=async()=>{setBusy(true);setError("");try{await post("/api/trip/reset");setHistory([]);setEvents([])}catch(e){setError(String(e))}finally{setBusy(false)}};
  const acknowledge=async()=>{try{if(data?.active_alert)await post(`/api/alerts/${data.active_alert.alert_id}/acknowledge`)}catch(e){setError(String(e))}};
  const feedback=async(id:number,value:string)=>{try{await post(`/api/events/${id}/feedback`,{feedback:value});await loadEvents()}catch(e){setError(String(e))}};

  const riskTone=(data?.risk_level||"LOW").toLowerCase();
  const signals:SignalMetric[] = data ? [
    {label:"Eye state",value:data.eye_state,detail:data.ear==null?"EAR unavailable":`EAR ${data.ear.toFixed(3)}`,tone:data.eye_state==="OPEN"?"ok":data.eye_state==="CLOSED"?"danger":"muted"},
    {label:"Mouth state",value:data.mouth_state,detail:data.mar==null?"MAR unavailable":`MAR ${data.mar.toFixed(3)}`,tone:data.mouth_state==="YAWN"?"warning":data.mouth_state==="NORMAL"?"ok":"muted"},
    {label:"Yawn duration",value:`${data.yawn_duration_ms} ms`,detail:`${data.yawns_5m} event${data.yawns_5m===1?"":"s"} / 5 min`,tone:data.yawn_duration_ms>=1200?"warning":""},
    {label:"Head pitch",value:angle(data.head_pose?.pitch),detail:"Forward head angle",tone:(data.head_pose?.pitch||0)>=20?"warning":""},
    {label:"Head-down duration",value:`${data.head_down_duration_ms} ms`,detail:"Pitch persistence",tone:data.head_down_duration_ms>=1500?"warning":""},
    {label:"Neck roll",value:angle(data.head_pose?.roll),detail:"Left / right tilt",tone:Math.abs(data.head_pose?.roll||0)>=25?"warning":""},
    {label:"Head-slump duration",value:`${data.head_slump_duration_ms} ms`,detail:"Pitch or side tilt",tone:data.head_slump_duration_ms>=1500?"danger":""},
    {label:"Phone",value:data.phone_detected?"DETECTED":"CLEAR",detail:data.phone_detected?`${data.phone_duration_ms} ms continuous`:`Detector ${data.phone_detector_status?.toLowerCase()||"unknown"}`,tone:data.phone_detected?"danger":"ok"},
    {label:"Risk score",value:`${Math.round(data.risk_score*100)} / 100`,detail:`Cause: ${data.primary_cause?.replaceAll("_"," ")||"none"}`,tone:riskTone},
    {label:"Risk level",value:data.risk_level,detail:"Contextual assessment",tone:riskTone},
  ] : [];

  return <main className="appShell">
    <header className="topbar">
      <div className="brand"><div className="brandMark">DG</div><div><p className="eyebrow">DRIVER MONITORING SYSTEM</p><h1>DriverGuard</h1></div></div>
      <div className="privacy"><span>ON-DEVICE VISION</span><span>LOCAL PREVIEW</span><span>NO IMAGE STORED</span></div>
      <div className={`connection ${connected?"online":"offline"}`}><i/>{connected?"SYSTEM ONLINE":"RECONNECTING"}</div>
    </header>

    <section className="controlPanel">
      <div className="controlGroup"><label>Input mode</label><div className="segmented"><button className={data?.mode!=="LIVE_CV"?"selected":""} onClick={()=>changeMode("SIMULATION")}>Simulation</button><button className={data?.mode==="LIVE_CV"?"selected":""} onClick={()=>changeMode("LIVE_CV")}>Live CV</button></div></div>
      <div className="controlGroup scenarioControl"><label htmlFor="scenario">Scenario</label><select id="scenario" value={data?.scenario||"NORMAL"} disabled={data?.mode==="LIVE_CV"} onChange={e=>selectScenario(e.target.value)}>{scenarios.map(s=><option key={s}>{s}</option>)}</select><small>{scenarioHelp[data?.scenario||"NORMAL"]}</small></div>
      <div className="controlGroup speedControl"><label>Vehicle speed <strong>{data?.speed_kmh.toFixed(0)||"0"} km/h</strong></label><input type="range" min="0" max="120" value={data?.speed_kmh||0} disabled={data?.mode==="LIVE_CV"} onChange={e=>post("/api/control",{speed_kmh:+e.target.value})}/></div>
      <button className="resetButton" onClick={resetTrip} disabled={busy}>{busy?"Resetting...":"Reset trip"}</button>
    </section>
    {error&&<div className="errorBanner">{error}</div>}

    <section className="cockpitGrid">
      <article className="cameraPanel">
        <div className="panelHeading"><div><p className="eyebrow">DRIVER CAMERA</p><h2>Cabin monitoring view</h2></div><div className="cameraHealth"><i className={data?.camera_status==="READY"?"ready":""}/>{data?.camera_status||"OFF"}</div></div>
        <div className="cameraShell">
          <div className="preview">
            {data?.mode==="LIVE_CV"&&<img className="annotatedPreview" src="/api/preview.mjpeg" alt="Mirrored driver camera with face landmarks"/>}
            {data?.mode!=="LIVE_CV"&&<div className="simulationVisual"><div className="simRoad"><span/></div><strong>{data?.scenario||"NORMAL"}</strong><p>{scenarioHelp[data?.scenario||"NORMAL"]}</p></div>}
            <div className="cameraHud topLeft">DMS CAM 01</div>
            <div className="cameraHud topRight"><i/> LIVE</div>
            <div className="focusCorner cornerTL"/><div className="focusCorner cornerTR"/><div className="focusCorner cornerBL"/><div className="focusCorner cornerBR"/>
            <div className="cameraHud bottomLeft">MIRRORED DRIVER VIEW</div>
            <div className="cameraHud bottomRight">{data?`${data.fps.toFixed(1)} FPS  /  ${data.latency_ms.toFixed(0)} MS`:"WAITING"}</div>
          </div>
          <div className="cameraFooter"><div><i/>Local processing active</div><span>Vision → Temporal → Risk</span><small>Preview is transient and never stored</small></div>
        </div>
      </article>

      <aside className="statusPanel">
        <div className="panelHeading"><div><p className="eyebrow">DRIVER STATUS</p><h2>Real-time signals</h2></div><span className="updated">LIVE</span></div>
        <div className="signalGrid">{signals.map(metric=><div className={`signalCard ${metric.tone||""}`} key={metric.label}><div><label>{metric.label}</label><small>{metric.detail}</small></div><strong>{metric.value}</strong></div>)}</div>

        <section className={`warningPanel ${data?.active_alert?data.active_alert.level.toLowerCase():"clear"}`}>
          <div className="warningIcon">{data?.active_alert?"!":"✓"}</div>
          <div className="warningCopy">
            <label>{data?.active_alert?`${data.active_alert.level} DRIVER ALERT`:"NO ACTIVE WARNING"}</label>
            <strong>{data?.active_alert?.message||"Driver state is currently stable"}</strong>
            <small>PERCLOS {((data?.perclos_60s||0)*100).toFixed(1)}% · Confidence {((data?.confidence||0)*100).toFixed(0)}%</small>
          </div>
          {data?.active_alert&&<button onClick={acknowledge} disabled={data.active_alert.acknowledged}>{data.active_alert.acknowledged?"Acknowledged":"Acknowledge"}</button>}
        </section>
      </aside>
    </section>

    <section className="lowerGrid">
      <article className="chartPanel"><div className="panelHeading"><div><p className="eyebrow">TEMPORAL MEMORY</p><h2>Fatigue trend</h2></div><span>EWMA · 0–1</span></div><div className="chart"><ResponsiveContainer><LineChart data={history}><CartesianGrid stroke="#e7ebef" vertical={false}/><YAxis domain={[0,1]} width={28} tick={{fill:"#7a8794",fontSize:11}}/><Tooltip contentStyle={{background:"#fff",border:"1px solid #dfe4e8",borderRadius:8}}/><Line type="monotone" dataKey="trend" stroke="#177e6d" strokeWidth={3} dot={false} isAnimationActive={false}/></LineChart></ResponsiveContainer></div></article>
      <article className="contextPanel"><div className="panelHeading"><div><p className="eyebrow">CONTEXT</p><h2>Risk composition</h2></div></div><div className="contextStats"><div><label>Fatigue</label><strong>{((data?.fatigue_score||0)*100).toFixed(0)}%</strong></div><div><label>Distraction</label><strong>{((data?.distraction_score||0)*100).toFixed(0)}%</strong></div><div><label>PERCLOS</label><strong>{((data?.perclos_60s||0)*100).toFixed(1)}%</strong></div><div><label>Speed</label><strong>{(data?.speed_kmh||0).toFixed(0)} <small>km/h</small></strong></div></div><p>Speed and trip duration multiply existing evidence; they never create risk on their own.</p></article>
    </section>

    <section className="eventsPanel"><div className="panelHeading"><div><p className="eyebrow">HUMAN IN THE LOOP</p><h2>Event history</h2></div><span>{events.length} metadata events</span></div><div className="tableWrap"><table><thead><tr><th>Time</th><th>Event</th><th>Duration</th><th>Speed</th><th>Risk</th><th>Level</th><th>Feedback</th></tr></thead><tbody>{events.length===0?<tr><td colSpan={7} className="empty">No events yet. Select DROWSY or PHONE_HIGHWAY in Simulation mode.</td></tr>:events.map(event=><tr key={event.id}><td>{new Date(event.timestamp).toLocaleTimeString()}</td><td>{event.event_type}</td><td>{event.duration_ms} ms</td><td>{event.speed_kmh.toFixed(0)} km/h</td><td>{Math.round(event.risk_score*100)}</td><td><b className={`levelPill ${event.risk_level.toLowerCase()}`}>{event.risk_level}</b></td><td>{event.feedback?<span className="feedbackDone">{event.feedback.replace("_"," ")}</span>:<div className="feedbackButtons"><button onClick={()=>feedback(event.id,"CORRECT")}>Correct</button><button onClick={()=>feedback(event.id,"FALSE_POSITIVE")}>False positive</button><button onClick={()=>feedback(event.id,"UNSURE")}>Unsure</button></div>}</td></tr>)}</tbody></table></div></section>
  </main>;
}

createRoot(document.getElementById("root")!).render(<App/>);
