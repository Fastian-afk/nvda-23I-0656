import json
from fastapi import APIRouter, HTTPException, Response
from fastapi.responses import HTMLResponse
from prometheus_client import generate_latest, CONTENT_TYPE_LATEST

from src.api.schemas import HealthResponse, ReadyResponse, ReplayConfigureRequest


DASHBOARD_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>NVDA Market Intelligence</title>
<style>
:root{color-scheme:dark;font:16px/1.5 system-ui,sans-serif;background:#0b1220;color:#e5e7eb}
*{box-sizing:border-box}body{margin:0;padding:32px;max-width:1100px;margin:auto}
h1{font-size:clamp(1.7rem,4vw,2.4rem);margin:0}.sub{color:#9ca3af;margin:5px 0 24px}
.top{display:flex;justify-content:space-between;align-items:center;gap:15px;flex-wrap:wrap}
button{background:#2563eb;border:0;border-radius:8px;color:white;padding:11px 16px;font-weight:650;cursor:pointer}
.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:14px;margin-top:24px}
.card{background:#111c2f;border:1px solid #263449;border-radius:12px;padding:18px;min-height:110px}
.label{color:#9ca3af;font-size:.88rem}.value{font-size:1.15rem;font-weight:650;margin-top:8px;overflow-wrap:anywhere}
.overlay{display:none;position:fixed;inset:0;background:#020617dd;align-items:center;justify-content:center;padding:18px;z-index:5}
.overlay.open{display:flex}.modal{width:min(560px,100%);background:#111c2f;border:1px solid #334155;border-radius:16px;padding:24px;box-shadow:0 20px 70px #0009}
label{display:block;color:#cbd5e1;margin:13px 0 5px}input{width:100%;padding:11px;border:1px solid #475569;border-radius:8px;background:#0b1220;color:#fff}
.row{display:grid;grid-template-columns:1fr 1fr;gap:12px}.banner{display:none;padding:12px;border-radius:8px;margin:12px 0;background:#064e3b;color:#d1fae5}.error{background:#7f1d1d;color:#fee2e2}
.hint{font-size:.84rem;color:#94a3b8}.actions{display:flex;gap:10px;justify-content:flex-end;margin-top:20px}
</style>
</head>
<body>
<div class="top"><div><h1>NVDA Market Intelligence</h1><p class="sub">Live replay and model runtime status</p></div>
<button id="openConfig">Configure / Switch Instructor Server</button></div>
<div id="banner" class="banner" role="status"></div>
<section class="grid">
<div class="card"><div class="label">Agent state</div><div class="value" id="state">Loading</div></div>
<div class="card"><div class="label">Readiness</div><div class="value" id="ready">Loading</div></div>
<div class="card"><div class="label">Last event</div><div class="value" id="event">-</div></div>
<div class="card"><div class="label">Active model</div><div class="value" id="model">-</div></div>
<div class="card"><div class="label">Drift</div><div class="value" id="drift">-</div></div>
<div class="card"><div class="label">Last receipt</div><div class="value" id="receipt">-</div></div>
<div class="card"><div class="label">Latest prediction</div><div class="value" id="prediction">-</div></div>
<div class="card"><div class="label">Last action</div><div class="value" id="action">-</div></div>
</section>
<div id="overlay" class="overlay" role="dialog" aria-modal="true" aria-labelledby="modalTitle">
<form id="configForm" class="modal">
<h2 id="modalTitle">Connect to instructor replay</h2>
<p class="hint">Credentials are held in memory for this process and are never shown in status endpoints.</p>
<div id="formBanner" class="banner"></div>
<label for="marketUrl">MARKET_API_URL</label><input id="marketUrl" type="url" required placeholder="https://instructor.example">
<label for="marketToken">MARKET_API_TOKEN</label><input id="marketToken" type="password" required autocomplete="new-password">
<label for="sessionId">SESSION_ID</label><input id="sessionId" required>
<div class="row"><div><label for="pollSeconds">POLL_SECONDS</label><input id="pollSeconds" type="number" min="1" max="300" value="5" required></div>
<div><label for="barsLimit">BARS_LIMIT</label><input id="barsLimit" type="number" min="30" max="7500" value="750" required></div></div>
<div class="actions"><button type="button" id="cancelConfig" style="background:#334155">Cancel</button><button type="submit">Connect &amp; Start Live Replay</button></div>
</form></div>
<script>
const overlay=document.getElementById('overlay'), banner=document.getElementById('banner'), formBanner=document.getElementById('formBanner');
function showModal(){overlay.classList.add('open')} document.getElementById('openConfig').onclick=showModal;
document.getElementById('cancelConfig').onclick=()=>overlay.classList.remove('open');
showModal();
async function refresh(){try{
 const [s,r]=await Promise.all([fetch('/agent/status'),fetch('/ready')]);
 const status=await s.json(), ready=r.ok?await r.json():{ready:false,model_version:null};
 document.getElementById('state').textContent=status.state;
 document.getElementById('ready').textContent=ready.ready?'READY':'NOT READY';
 document.getElementById('event').textContent=status.last_event_id||'-';
 document.getElementById('model').textContent=status.model_version||ready.model_version||'-';
 document.getElementById('drift').textContent=status.drift_detected?'DETECTED':'CLEAR';
 document.getElementById('receipt').textContent=status.last_receipt_id||'-';
 document.getElementById('action').textContent=status.last_action||'-';
  const p=await fetch('/prediction/latest'); if(p.ok){const pred=await p.json();document.getElementById('prediction').textContent=pred.status+(pred.direction?' / '+pred.direction:'');}
 }catch(e){document.getElementById('ready').textContent='UNAVAILABLE';}}
document.getElementById('configForm').addEventListener('submit',async e=>{e.preventDefault();formBanner.style.display='block';formBanner.className='banner';formBanner.textContent='Connecting...';
 try{const response=await fetch('/replay/configure',{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({
 market_api_url:document.getElementById('marketUrl').value,market_api_token:document.getElementById('marketToken').value,
 session_id:document.getElementById('sessionId').value,poll_seconds:Number(document.getElementById('pollSeconds').value),
 bars_limit:Number(document.getElementById('barsLimit').value)})});
 const result=await response.json();if(!response.ok)throw new Error(result.detail||'Configuration failed');
 formBanner.textContent='Replay configured for '+result.session_id+' at '+result.market_api_url;banner.style.display='block';banner.textContent='Live replay configured. Status refreshes every 3 seconds.';
 document.getElementById('marketToken').value='';setTimeout(()=>overlay.classList.remove('open'),1200);refresh();
 }catch(error){formBanner.className='banner error';formBanner.textContent=error.message;}});
refresh();setInterval(refresh,3000);
</script></body></html>"""


def create_router(runtime) -> APIRouter:
    router = APIRouter()

    @router.get("/", response_class=HTMLResponse, include_in_schema=False)
    def dashboard():
        return DASHBOARD_HTML

    @router.post("/replay/configure")
    def configure_replay(configuration: ReplayConfigureRequest):
        try:
            runtime.configure_replay(
                configuration.market_api_url,
                configuration.market_api_token.get_secret_value(),
                configuration.session_id,
                configuration.poll_seconds,
                configuration.bars_limit,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {
            "status": "configured",
            "mode": "replay",
            "market_api_url": runtime.market_api_url,
            "session_id": runtime.session_id,
            "poll_seconds": runtime.poll_seconds,
        }

    @router.get("/health", response_model=HealthResponse)
    def health():
        return {"status": "alive", "roll_no": "23I-0656"}

    @router.get("/ready", response_model=ReadyResponse)
    def ready():
        if not runtime.ready:
            raise HTTPException(status_code=503, detail="Serving model is not ready")
        return {"ready": True, "model_version": runtime.model_version}

    @router.get("/prediction/latest")
    def latest_prediction():
        row = runtime.database.get_latest_prediction()
        if row is None:
            raise HTTPException(status_code=404, detail="No prediction exists")
        return json.loads(row["payload_json"])

    @router.get("/metrics")
    def metrics():
        return Response(generate_latest(runtime.registry), media_type=CONTENT_TYPE_LATEST)

    @router.get("/agent/status")
    def agent_status():
        return {
            "roll_no": "23I-0656",
            "last_event_id": runtime.state.last_event_id,
            "state": runtime.state.state,
            "last_action": runtime.state.last_action,
            "model_version": runtime.model_version,
            "drift_detected": runtime.state.drift_detected,
            "last_receipt_id": runtime.state.last_receipt_id,
        }

    return router
