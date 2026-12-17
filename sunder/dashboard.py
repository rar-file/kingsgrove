"""A live view of SUNDER's training for a phone.   python sunder/dashboard.py

Read-only: it looks at runs/main/log.txt and elo.jsonl and asks nvidia-smi for the card's health. It never loads
PyTorch or touches CUDA, and only listens on the Tailscale address, so nothing else on the network can see it.
"""
import argparse, ctypes, json, os, re, subprocess, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
LINE = re.compile(
    r"^(\d\d:\d\d:\d\d)  gen (\d+)\+  step ([\d,]+)  ([\d,]+) moves/s  ([\d.]+) games/s, (\d+) plies each  mate (\d+)% draw (\d+)% "
    r"\(too long (\d+)%\) tables (\d+)%  from surprises (\d+)%  \|  result loss ([\d.]+)  policy gap (-?[\d.]+)  length ([\d.]+)  \|  .*surprises (\d+)%")
KEYS = ("gen", "step", "moves", "games", "plies", "mate", "draw", "long", "tables", "fork", "loss", "gap", "length", "odd")


def seconds(clock):
    h, m, s = map(int, clock.split(":"))
    return h * 3600 + m * 60 + s


def read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "replace").splitlines()
    except FileNotFoundError:
        return []


class State:
    def __init__(self, run):
        self.run, self.lock, self.gpu, self.gpu_at, self.cache, self.cache_at = run, threading.Lock(), None, 0, None, 0

    def card(self):
        if time.time() - self.gpu_at > 4:
            self.gpu_at = time.time()
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=name,temperature.gpu,power.draw,power.limit,utilization.gpu,memory.used,memory.total",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=4,
                                     creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout.strip().splitlines()[0].split(", ")
                num = lambda x: float(x) if re.fullmatch(r"[\d.]+", x) else None
                self.gpu = dict(zip(("name", "temp", "power", "power_max", "busy", "used", "total"), [out[0]] + [num(x) for x in out[1:]]))
            except (OSError, subprocess.SubprocessError, IndexError):
                self.gpu = None
        return self.gpu

    def snapshot(self):
        with self.lock:                                                  # every phone and tab shares one answer
            if self.cache and time.time() - self.cache_at < 3:
                return self.cache
            log, rows, notes = os.path.join(self.run, "log.txt"), [], []
            elo = []
            for l in read(os.path.join(self.run, "elo.jsonl")):
                try:
                    elo.append(json.loads(l))
                except ValueError:
                    pass                                                 # a line that's still being written
            lines = [l for l in read(log) if l.strip()]
            games = moves = 0.0
            before, day, hours = None, 0, None
            for l in lines:
                clock = l[:8]
                if not re.fullmatch(r"\d\d:\d\d:\d\d", clock):
                    continue
                now = seconds(clock)
                if before is not None and now < before - 43200:
                    day += 86400
                gap = 0 if before is None else now + (86400 if now < before - 43200 else 0) - before
                before = now
                m = LINE.match(l)
                if m:
                    r = dict(zip(KEYS, (float(x.replace(",", "")) for x in m.groups()[1:])))
                    r["t"], r["clock"] = now + day, clock[:5]
                    rows.append(r)
                    games += r["games"] * min(gap, 80)
                    moves += r["moves"] * min(gap, 80)
                else:
                    text = l[10:]
                    notes.append({"clock": clock[:5], "text": text.lstrip("* "), "star": text.startswith("***")})
                    if text.startswith("***") or "carrying on" in text or "starting from" in text:
                        games = moves = 0.0                              # counted exactly in elo.jsonl from here back
                    h = re.search(r"([\d.]+) hours$", text)
                    if h:
                        hours, began = float(h.group(1)), now + day
            last = elo[-1] if elo else {}
            age = time.time() - os.path.getmtime(log) if lines else None
            done = bool(lines) and "Finished cleanly" in lines[-1]
            state = "none" if not lines else "done" if done else "live" if age < 150 else "quiet" if age < 900 else "stopped"
            left = None
            if hours and lines and state in ("live", "quiet"):
                left = max(0, hours * 3600 - (before + day - began) - age)
            fit = rows if len(rows) <= 240 else [rows[round(i * (len(rows) - 1) / 239)] for i in range(240)]
            sf = next(({"gen": r["gen"], "scale": r.get("sf_scale"), **(r["vs_sf"][-1] if "vs_sf" in r else {"level": 1320, "result": r["vs_sf1320"]})}
                       for r in reversed(elo) if "vs_sf" in r or "vs_sf1320" in r), None)
            self.cache = {
                "state": state, "age": age, "left": left, "gen": int(max([last.get("gen", 0)] + [r["gen"] for r in rows[-1:]])), "now": rows[-1] if rows else None,
                "games": last.get("games", 0) + games, "moves": last.get("moves", 0) + moves, "exact": not (games or moves),
                "rows": fit, "elo": elo, "sf": sf, "gpu": self.card(), "log": [l[:400] for l in lines[-10:]][::-1], "notes": notes[-30:][::-1]}
            self.cache_at = time.time()
            return self.cache


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,viewport-fit=cover"><title>Kingsgrove training</title>
<meta name="theme-color" content="#101010"><meta name="apple-mobile-web-app-capable" content="yes"><meta name="apple-mobile-web-app-status-bar-style" content="black">
<style>
:root{color-scheme:dark;--page:#101010;--card:#191919;--ink:#efefef;--soft:#9c9c9c;--line:#303030;--a:#3987e5;--b:#199e70;--c:#c98500;--good:#0aac23;--warn:#fab219;--bad:#dc3c3d}
*{box-sizing:border-box;margin:0}body{background:var(--page);color:var(--ink);font:15px/1.4 -apple-system,system-ui,"Segoe UI",sans-serif;-webkit-text-size-adjust:100%;
padding:calc(14px + env(safe-area-inset-top)) calc(14px + env(safe-area-inset-right)) calc(28px + env(safe-area-inset-bottom)) calc(14px + env(safe-area-inset-left));max-width:1000px;margin:auto}
header{display:flex;align-items:center;justify-content:space-between;gap:12px;margin-bottom:14px}h1{font-size:20px;letter-spacing:.06em}
.pill{display:flex;align-items:center;gap:7px;font-size:13px;color:var(--ink);text-align:right}.dot{width:9px;height:9px;border-radius:50%;background:var(--soft);flex:none}
.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px}.wide{grid-column:1/-1}.card{background:var(--card);border-radius:12px;padding:13px 14px;min-width:0}
h2{font-size:14px;font-weight:600}.k{font-size:13px;color:var(--soft)}.v{font-size:27px;font-weight:650;line-height:1.2;margin-top:2px;overflow-wrap:anywhere}.s{font-size:12.5px;color:var(--soft);margin-top:3px}
.hero .v{font-size:40px}svg{display:block;width:100%;margin-top:8px;touch-action:pan-y;overflow:visible}svg text{fill:var(--soft);font-size:11px}
.keys{display:flex;flex-wrap:wrap;gap:4px 16px;margin-top:8px;font-size:13px}.keys i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px}.keys b{font-weight:650}
.meter{margin-top:10px}.meter div:first-child{display:flex;justify-content:space-between;font-size:13px}.track{height:8px;border-radius:4px;background:var(--line);margin-top:4px;overflow:hidden}.track i{display:block;height:100%;border-radius:4px;background:var(--a)}
.tip{font-size:12.5px;color:var(--ink);min-height:18px;margin-top:4px}.none{color:var(--soft);font-size:13.5px;padding:18px 0 8px}
ul{list-style:none;padding:0;margin-top:6px}li{padding:8px 0;border-top:1px solid var(--line);font-size:13.5px;overflow-wrap:anywhere}li:first-child{border:0}li span{color:var(--soft);margin-right:8px;font-variant-numeric:tabular-nums}
pre{white-space:pre-wrap;overflow-wrap:anywhere;font:11.5px/1.5 ui-monospace,Menlo,Consolas,monospace;color:var(--soft);margin-top:8px}pre div{padding:6px 0;border-top:1px solid var(--line)}pre div:first-child{border:0;color:var(--ink)}
details{margin-top:8px}summary{font-size:13px;color:var(--soft);padding:6px 0;cursor:pointer}table{width:100%;border-collapse:collapse;font-size:12.5px;font-variant-numeric:tabular-nums}td,th{text-align:right;padding:5px 2px;border-top:1px solid var(--line);font-weight:400}th{color:var(--soft)}td:first-child,th:first-child{text-align:left}
@media(min-width:720px){.grid{grid-template-columns:repeat(4,minmax(0,1fr))}.half{grid-column:span 2}}@media(max-width:719px){.half{grid-column:1/-1}}
</style></head><body>
<header><h1>Kingsgrove</h1><div class="pill"><span id="state">Loading</span><span class="dot" id="dot"></span></div></header>
<div class="grid">
<section class="card wide hero"><div class="k">Elo gained since Generation 0</div><div class="v" id="elo">–</div><div class="s" id="elo1"></div><div class="s" id="elo2"></div></section>
<section class="card"><div class="k">Generation</div><div class="v" id="gen">–</div><div class="s" id="genS"></div></section>
<section class="card"><div class="k">Training step</div><div class="v" id="step">–</div><div class="s" id="left"></div></section>
<section class="card"><div class="k">Games a second</div><div class="v" id="gs">–</div><div class="s" id="gt"></div></section>
<section class="card"><div class="k">Moves a second</div><div class="v" id="ms">–</div><div class="s" id="mt"></div></section>
<section class="card wide"><h2>Graphics card</h2><div class="s" id="gname"></div><div id="gpu"></div></section>
<section class="card wide"><h2>Elo by generation</h2><div class="s">Each step is a match against the generation before. Generation 0 counts as 0.</div><div id="cElo"></div></section>
<section class="card half"><h2>Result loss</h2><div class="s">How badly it misjudges who wins. Lower is better.</div><div id="cLoss"></div></section>
<section class="card half"><h2>Policy gap</h2><div class="s">How far its first instinct is from its own search. Lower is better.</div><div id="cGap"></div></section>
<section class="card wide"><h2>How games end</h2><div class="s">“Endgame tables” are games that got down to 5 pieces, where Syzygy gives the exact result, win or draw.</div><div class="keys" id="endK"></div><div id="cEnd"></div>
<div class="meter"><div><span>Games started from a surprise position</span><b id="fork">–</b></div><div class="track"><i id="forkB" style="width:0"></i></div></div></section>
<section class="card wide"><h2>Milestones</h2><ul id="notes"></ul></section>
<section class="card wide"><h2>Latest log lines</h2><pre id="log"></pre><details><summary>Recent numbers as a table</summary><table id="tab"></table></details></section>
</div>
<script>
const $=i=>document.getElementById(i),N=(x,d=0)=>x==null?"–":x.toLocaleString("en-GB",{minimumFractionDigits:d,maximumFractionDigits:d});
const big=x=>x>=1e9?N(x/1e9,2)+" billion":x>=1e6?N(x/1e6,2)+" million":N(Math.round(x)),sign=x=>(x>0?"+":x<0?"−":"")+N(Math.abs(x));
const put=(i,t)=>{$(i).textContent=t},E=(t,a={},p)=>{const e=document.createElementNS("http://www.w3.org/2000/svg",t);for(const k in a)e.setAttribute(k,a[k]);p&&p.append(e);return e};
const held={};
function frame(id,H,lo,hi,fmt){const box=$(id);box.textContent="";const W=Math.max(260,box.clientWidth),L=40,R=10,T=8,B=20,s=E("svg",{viewBox:`0 0 ${W} ${H}`,height:H,role:"img"});
 const y=v=>T+(H-T-B)*(1-(v-lo)/(hi-lo||1));for(let i=0;i<=3;i++){const v=lo+(hi-lo)*i/3;E("line",{x1:L,x2:W-R,y1:y(v),y2:y(v),stroke:"#303030"},s);E("text",{x:L-6,y:y(v)+4,"text-anchor":"end"},s).textContent=fmt(v)}
 box.append(s);const tip=document.createElement("div");tip.className="tip";tip.setAttribute("aria-live","off");box.append(tip);return{s,W,H,L,R,T,B,y,tip}}
function touch(id,f,n,x,text,mark){const g=E("line",{y1:f.T,y2:f.H-f.B,stroke:"#9c9c9c","stroke-width":1,visibility:"hidden"},f.s);
 const show=i=>{held[id]=i;g.setAttribute("x1",x(i));g.setAttribute("x2",x(i));g.setAttribute("visibility","visible");f.tip.textContent=text(i);mark&&mark(i)};
 const at=e=>{const r=f.s.getBoundingClientRect(),p=(e.clientX-r.left)*f.W/r.width;let b=0;for(let i=1;i<n;i++)if(Math.abs(x(i)-p)<Math.abs(x(b)-p))b=i;show(b)};
 f.s.addEventListener("pointerdown",at);f.s.addEventListener("pointermove",at);f.s.addEventListener("pointerleave",e=>{if(e.pointerType=="mouse"){delete held[id];g.setAttribute("visibility","hidden");f.tip.textContent=""}});
 if(held[id]!=null&&held[id]<n)show(held[id])}
function ends(f,a,b){E("text",{x:f.L,y:f.H-4},f.s).textContent=a;E("text",{x:f.W-f.R,y:f.H-4,"text-anchor":"end"},f.s).textContent=b}
function none(id,t){const b=$(id);b.textContent="";const d=document.createElement("div");d.className="none";d.textContent=t;b.append(d)}
function line(id,rows,key,label){if(rows.length<2)return none(id,"Training steps haven't started yet.");const v=rows.map(r=>r[key]),hi=Math.max(...v)*1.05||1,f=frame(id,170,0,hi,x=>N(x,hi<3?2:1));
 const t0=rows[0].t,t1=rows.at(-1).t,x=i=>f.L+(f.W-f.L-f.R)*(rows[i].t-t0)/((t1-t0)||1);
 E("path",{d:v.map((a,i)=>(i?"L":"M")+x(i).toFixed(1)+" "+f.y(a).toFixed(1)).join(""),fill:"none",stroke:"#3987e5","stroke-width":2,"stroke-linejoin":"round","stroke-linecap":"round"},f.s);
 const c=E("circle",{r:4.5,fill:"#3987e5",stroke:"#191919","stroke-width":2,cx:x(v.length-1),cy:f.y(v.at(-1))},f.s);ends(f,rows[0].clock,rows.at(-1).clock);
 touch(id,f,rows.length,x,i=>`${rows[i].clock}  step ${N(rows[i].step)}  ${label} ${N(v[i],3)}`,i=>{c.setAttribute("cx",x(i));c.setAttribute("cy",f.y(v[i]))});if(held[id]==null)f.tip.textContent=`Now ${N(v.at(-1),3)}`}
function elo(rows){if(!rows.length)return none("cElo","The first Elo check runs after about 20 minutes of training.");const p=[{gen:0,ladder:0}].concat(rows),v=p.map(r=>r.ladder);let lo=Math.min(0,...v),hi=Math.max(50,...v);hi+=(hi-lo)*.08;
 const f=frame("cElo",200,lo,hi,x=>N(Math.round(x))),x=i=>f.L+6+(f.W-f.L-f.R-12)*i/(p.length-1);E("path",{d:v.map((a,i)=>(i?"L":"M")+x(i)+" "+f.y(a)).join(""),fill:"none",stroke:"#3987e5","stroke-width":2,"stroke-linejoin":"round"},f.s);
 if(p.length<40)v.forEach((a,i)=>E("circle",{cx:x(i),cy:f.y(a),r:4.5,fill:"#3987e5",stroke:"#191919","stroke-width":2},f.s));ends(f,"Gen 0","Gen "+p.at(-1).gen);
 touch("cElo",f,p.length,x,i=>i?`Gen ${p[i].gen}: ${sign(p[i].ladder)} in total, ${sign(p[i].diff)} ± ${p[i].err} on the last one`:"Gen 0: random weights")}
const K=[["mate","Checkmate","#3987e5"],["tables","Endgame tables","#199e70"],["draw","Other draws","#c98500"]];
function endings(rows){if(!rows.length)return none("cEnd","No finished games yet.");const n=Math.min(48,rows.length),r=[...Array(n)].map((_,i)=>rows[n<2?0:Math.round(i*(rows.length-1)/(n-1))]),f=frame("cEnd",170,0,100,x=>N(x)+"%"),w=(f.W-f.L-f.R)/n,x=i=>f.L+w*(i+.5);
 r.forEach((q,i)=>{let b=0;const all=K.reduce((s,k)=>s+q[k[0]],0)||1;for(const[k,,c]of K){const h=100*q[k]/all;if(h>0){const top=f.y(b+h),ht=f.y(b)-top;E("rect",{x:x(i)-Math.min(w-2,24)/2,width:Math.max(1,Math.min(w-2,24)),y:top,height:Math.max(.5,ht-(b+h<99.5?2:0)),fill:c},f.s);b+=h}}});
 ends(f,r[0].clock,r.at(-1).clock);touch("cEnd",f,n,x,i=>`${r[i].clock}  `+K.map(k=>`${k[1].toLowerCase()} ${r[i][k[0]]}%`).join(", "))}
function meter(p,name,text,part,warn,bad){const d=document.createElement("div");d.className="meter";const a=document.createElement("div"),l=document.createElement("span"),b=document.createElement("b"),t=document.createElement("div"),i=document.createElement("i");
 const s=bad&&part>=bad?"bad":warn&&part>=warn?"warn":"";l.textContent=name;b.textContent=text+(s=="bad"?"  ⚠ too hot":s=="warn"?"  ▲ warm":"");t.className="track";i.style.width=Math.min(100,100*part)+"%";if(s)i.style.background=`var(--${s})`;a.append(l,b);t.append(i);d.append(a,t);p.append(d)}
let data;
function draw(){const d=data,n=d.now,S={live:["Training","good"],quiet:["Quiet, probably an Elo check","warn"],stopped:["No news for a while","bad"],done:["Finished","soft"],none:["Not started","soft"]}[d.state];
 const m=d.age==null?"":d.age<90?Math.round(d.age)+"s ago":Math.round(d.age/60)+" min ago";put("state",S[0]+(m?" · "+m:""));$("dot").style.background=`var(--${S[1]})`;
 const e=d.elo.at(-1);put("elo",e?sign(e.ladder):"None yet");put("elo1",e?`Gen ${e.gen} vs Gen ${e.gen-1}: ${sign(e.diff)} ± ${e.err} (${e.vs_last.join(" won, ").replace(/ won, (\d+)$/," drawn, $1")} lost)`:"The first check runs after about 20 minutes.");
 const q=d.sf;put("elo2",q?`Stockfish ${q.level?"held to "+q.level:"at full strength"}, Gen ${q.gen}: ${q.result[0]} won, ${q.result[1]} drawn, ${q.result[2]} lost`+(q.scale!=null?`, so about ${N(q.scale)}`:!q.level?"":q.result[0]?", so far above "+q.level:", so far below "+q.level):"Stockfish check: every third generation. This gain is against itself, not a chess rating.");
 put("gen",N(d.gen));put("genS",d.state=="done"?"":"Working on Gen "+(d.gen+1));put("step",n?N(n.step):"–");put("left",d.left==null?"":d.left>3600?N(d.left/3600,1)+" hours left":Math.round(d.left/60)+" min left");
 put("gs",n?N(n.games,1):"–");put("ms",n?N(n.moves):"–");const c=d.exact?"":"About ";put("gt",c+big(d.games)+" games so far");put("mt",c+big(d.moves)+" moves so far");
 const g=d.gpu,p=$("gpu");p.textContent="";if(g){put("gname",g.name);meter(p,"Temperature",N(g.temp)+" °C",g.temp/100,.8,.88);meter(p,"Power",`${N(g.power)} of ${N(g.power_max)} W`,g.power/g.power_max);meter(p,"Busy",N(g.busy)+"%",g.busy/100);meter(p,"Memory",`${N(g.used/1024,1)} of ${N(g.total/1024,1)} GB`,g.used/g.total)}else put("gname","nvidia-smi isn't answering.");
 const tr=d.rows.filter(r=>r.step>0&&r.loss>0);elo(d.elo);line("cLoss",tr,"loss","result loss");line("cGap",tr,"gap","policy gap");endings(d.rows);
 const k=$("endK");k.textContent="";if(n)for(const[a,b,c]of K){const s=document.createElement("span"),i=document.createElement("i"),v=document.createElement("b");i.style.background=c;v.textContent=" "+n[a]+"%";s.append(i,b,v);k.append(s)}
 put("fork",n?n.fork+"%":"–");$("forkB").style.width=(n?n.fork:0)+"%";
 const u=$("notes");u.textContent="";for(const x of d.notes){const l=document.createElement("li"),s=document.createElement("span");s.textContent=x.clock;l.append(s,x.text);u.append(l)}
 const o=$("log");o.textContent="";for(const x of d.log){const l=document.createElement("div");l.textContent=x;o.append(l)}
 const t=$("tab");t.textContent="";const row=(c,h)=>{const r=document.createElement("tr");c.forEach(a=>{const q=document.createElement(h);q.textContent=a;r.append(q)});t.append(r)};row(["Time","Step","Loss","Gap","Mate","Tables","Draw","Fork"],"th");d.rows.slice(-15).reverse().forEach(r=>row([r.clock,N(r.step),N(r.loss,2),N(r.gap,2),r.mate+"%",r.tables+"%",r.draw+"%",r.fork+"%"],"td"))}
async function load(){try{const r=await fetch("api",{cache:"no-store"});if(!r.ok)throw 0;data=await r.json();draw()}catch(e){put("state","Can't reach the PC");$("dot").style.background="var(--bad)"}}
load();setInterval(()=>{if(!document.hidden)load()},5000);document.addEventListener("visibilitychange",()=>{if(!document.hidden)load()});let w=innerWidth;addEventListener("resize",()=>{if(data&&innerWidth!=w){w=innerWidth;draw()}});
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="100.73.177.8")
    ap.add_argument("--port", type=int, default=8050)
    ap.add_argument("--run", default=os.path.join(HERE, "..", "runs", "main"))
    a = ap.parse_args()
    if os.name == "nt":                                                  # below-normal priority: training always comes first
        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)
    state = State(a.run)

    class Handler(BaseHTTPRequestHandler):
        timeout = 20

        def do_GET(self):
            path = self.path.split("?")[0]
            if path == "/":
                body, kind = PAGE.encode(), "text/html; charset=utf-8"
            elif path == "/api":
                body, kind = json.dumps(state.snapshot()).encode(), "application/json"
            else:
                return self.send_error(404)
            self.send_response(200)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *_):
            pass

    while True:
        try:
            server = ThreadingHTTPServer((a.host, a.port), Handler)
            break
        except OSError as e:                                             # Tailscale may still be starting
            print(f"Can't listen on {a.host}:{a.port} yet ({e}). Trying again in 10 seconds.", flush=True)
            time.sleep(10)
    print(f"Dashboard at http://{a.host}:{a.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
