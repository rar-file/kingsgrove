"""Interactive web board for playing SUNDER (including 384x8 Big Brain + Syzygy) live."""
import argparse
import glob
import json
import math
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import chess
import chess.syzygy
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import net as N
N.SIZES.update({"384x8": (384, 8), "384x12": (384, 12), "512x8": (512, 8), "512x12": (512, 12)})

from search import Search
from test_rules import ref

HTML = r"""<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>SUNDER Live Board</title>
<style>
*{box-sizing:border-box;font-family:system-ui,-apple-system,sans-serif}
body{margin:0;background:#181a1b;color:#eee;display:flex;flex-wrap:wrap;gap:18px;padding:16px;justify-content:center;align-items:flex-start}
.wrap{position:relative;width:min(92vw,520px);height:min(92vw,520px);user-select:none}
.board{display:grid;grid-template-columns:repeat(8,1fr);grid-template-rows:repeat(8,1fr);width:100%;height:100%;border:3px solid #333;border-radius:6px;overflow:hidden}
.sq{display:flex;align-items:center;justify-content:center;font-size:min(9vw,50px);cursor:pointer;position:relative;line-height:1}
.light{background:#eeeed2;color:#111}.dark{background:#769656;color:#111}
.sq.sel{box-shadow:inset 0 0 0 4px #f6f669}
.sq.last{background-image:linear-gradient(rgba(246,246,105,.45),rgba(246,246,105,.45))}
.sq.hint::after{content:"";width:28%;height:28%;border-radius:50%;background:rgba(0,0,0,.22);position:absolute}
.wpc{color:#fff;text-shadow:0 1px 3px #000,0 0 2px #000}
.bpc{color:#181818;text-shadow:0 1px 1px rgba(255,255,255,.25)}
svg.ov{position:absolute;inset:0;width:100%;height:100%;pointer-events:none}
.panel{width:min(92vw,360px);background:#222527;border:1px solid #34383b;border-radius:10px;padding:14px;display:flex;flex-direction:column;gap:10px}
.row{display:flex;gap:8px;flex-wrap:wrap;align-items:center}
button,select,input{background:#2e3235;color:#eee;border:1px solid #454a4f;border-radius:6px;padding:7px 10px;font-size:14px;cursor:pointer}
button:hover{background:#3a4044}
button.pri{background:#4f8a3e;border-color:#5fa34b;font-weight:600}
.wdl{height:18px;border-radius:6px;overflow:hidden;display:flex;background:#333;font-size:11px;font-weight:700}
.wdl div{display:flex;align-items:center;justify-content:center;transition:width .2s}
.wbar{background:#eee;color:#111}.dbar{background:#777;color:#fff}.lbar{background:#222;color:#eee}
.mono{font-family:ui-monospace,Consolas,monospace;font-size:13px;color:#b8c0c8;word-break:break-word}
.big{font-size:20px;font-weight:700;color:#8be36b}
</style></head><body>
<div class="wrap">
  <div id="board" class="board"></div>
  <svg id="ov" class="ov" viewBox="0 0 800 800"></svg>
</div>
<div class="panel">
  <div class="row" style="justify-content:space-between">
    <strong style="font-size:18px">SUNDER Live</strong>
    <span id="status" class="mono">Ready</span>
  </div>
  <div class="row">
    <label class="mono">Brain:</label>
    <select id="model" onchange="setModel()">__MODELS__</select>
  </div>
  <div class="row">
    <label class="mono">Play as:</label>
    <select id="side"><option value="w">SUNDER = White</option><option value="b" selected>SUNDER = Black (vs Li White)</option><option value="n">Manual / Analysis</option></select>
    <select id="secs"><option value="0.5">0.5s</option><option value="1.0" selected>1.0s</option><option value="2.0">2.0s</option></select>
  </div>
  <div class="row">
    <button class="pri" onclick="thinkNow()">Think Now</button>
    <button onclick="undo()">Undo</button>
    <button onclick="flip^=1;draw()">Flip</button>
    <button onclick="resetGame()">New Game</button>
  </div>
  <div class="wdl"><div id="wb" class="wbar" style="width:33%"></div><div id="db" class="dbar" style="width:34%"></div><div id="lb" class="lbar" style="width:33%"></div></div>
  <div id="best" class="big">-</div>
  <div id="info" class="mono">Click a piece to move, or paste Li's FEN below.</div>
  <div class="row"><input id="fenIn" placeholder="Paste FEN..." style="flex:1"><button onclick="loadFen()">Load</button></div>
  <div id="fenOut" class="mono" style="font-size:11px;opacity:.7"></div>
</div>
<script>
const P={P:"♙",N:"♘",B:"♗",R:"♖",Q:"♕",K:"♔",p:"♟",n:"♞",b:"♝",r:"♜",q:"♛",k:"♚"};
let st={fen:"",moves:[],legal:[],turn:"w",over:null},sel=null,flip=0,arrow=null,last=null;
async function api(url,body){
  const r=await fetch(url,{method:body?"POST":"GET",headers:{"Content-Type":"application/json"},body:body?JSON.stringify(body):undefined});
  return r.json();
}
function parseBoard(fen){
  const rows=fen.split(" ")[0].split("/"), g=[];
  for(const r of rows){const row=[];for(const c of r){if(+c)for(let i=0;i<+c;i++)row.push("");else row.push(c);}g.push(row);}
  return g;
}
function sqName(r,c){return "abcdefgh"[c]+(8-r);}
function sqXY(name){const c=name.charCodeAt(0)-97,r=8-parseInt(name[1]);return [flip?7-c:c,flip?7-r:r];}
function draw(){
  const b=document.getElementById("board"), g=parseBoard(st.fen);
  b.innerHTML="";
  const targets=new Set(sel?st.legal.filter(m=>m.startsWith(sel)).map(m=>m.slice(2,4)):[]);
  for(let vr=0;vr<8;vr++)for(let vc=0;vc<8;vc++){
    const r=flip?7-vr:vr, c=flip?7-vc:vc, nm=sqName(r,c), pc=g[r][c];
    const d=document.createElement("div");
    d.className="sq "+((r+c)%2?"dark":"light")+(sel===nm?" sel":"")+(targets.has(nm)?" hint":"")+(last&&(last[0]===nm||last[1]===nm)?" last":"");
    if(pc){const s=document.createElement("span");s.className=pc===pc.toUpperCase()?"wpc":"bpc";s.textContent=P[pc];d.appendChild(s);}
    d.onclick=()=>onSq(nm,pc);
    b.appendChild(d);
  }
  const ov=document.getElementById("ov"); ov.innerHTML="";
  if(arrow){
    const [x1,y1]=sqXY(arrow.slice(0,2)), [x2,y2]=sqXY(arrow.slice(2,4));
    const ax=x1*100+50,ay=y1*100+50,bx=x2*100+50,by=y2*100+50,dx=bx-ax,dy=by-ay,L=Math.hypot(dx,dy)||1;
    const ex=bx-dx/L*22, ey=by-dy/L*22;
    ov.innerHTML=`<defs><marker id="ah" markerWidth="6" markerHeight="6" refX="3" refY="3" orient="auto"><path d="M0,0 L6,3 L0,6 Z" fill="rgba(50,220,90,.9)"/></marker></defs><line x1="${ax}" y1="${ay}" x2="${ex}" y2="${ey}" stroke="rgba(50,220,90,.85)" stroke-width="18" stroke-linecap="round" marker-end="url(#ah)"/>`;
  }
  document.getElementById("fenOut").textContent=st.fen;
}
async function onSq(nm,pc){
  if(sel&&st.legal.some(m=>m.startsWith(sel+nm))){
    let uci=sel+nm;
    if(st.legal.includes(uci+"q")) uci+="q";
    sel=null; await playMove(uci); return;
  }
  sel=(pc&&st.legal.some(m=>m.startsWith(nm)))?nm:null; draw();
}
async function playMove(uci){
  const r=await api("/api/push",{uci}); st=r; last=[uci.slice(0,2),uci.slice(2,4)]; arrow=null; draw();
  if(!st.over && document.getElementById("side").value===st.turn) await thinkNow();
}
async function thinkNow(){
  document.getElementById("status").textContent="Thinking...";
  const secs=parseFloat(document.getElementById("secs").value);
  const r=await api("/api/think",{secs});
  if(r.best){
    arrow=r.best;
    document.getElementById("best").textContent=`Best: ${r.best} (${r.cp>=0?"+":""}${(r.cp/100).toFixed(2)})`;
    document.getElementById("info").textContent=`${r.nodes.toLocaleString()} nodes (${r.nps.toLocaleString()}/s) · depth ${r.depth} · pv: ${r.pv}`;
    const tot=r.wdl[0]+r.wdl[1]+r.wdl[2]||1;
    document.getElementById("wb").style.width=(100*r.wdl[0]/tot)+"%";
    document.getElementById("db").style.width=(100*r.wdl[1]/tot)+"%";
    document.getElementById("lb").style.width=(100*r.wdl[2]/tot)+"%";
    if(document.getElementById("side").value===st.turn){
      const p=await api("/api/push",{uci:r.best}); st=p; last=[r.best.slice(0,2),r.best.slice(2,4)];
    }
  }
  document.getElementById("status").textContent=st.over?("Over: "+st.over):"Ready";
  draw();
}
async function undo(){st=await api("/api/undo",{});arrow=null;sel=null;draw();}
async function resetGame(){st=await api("/api/reset",{});arrow=null;last=null;sel=null;draw();if(document.getElementById("side").value==="w")await thinkNow();}
async function loadFen(){st=await api("/api/fen",{fen:document.getElementById("fenIn").value});arrow=null;last=null;sel=null;draw();}
async function setModel(){document.getElementById("status").textContent="Loading net...";await api("/api/model",{path:document.getElementById("model").value});document.getElementById("status").textContent="Ready";}
resetGame();
</script></body></html>"""


class LiveEngine:
    def __init__(self, models):
        self.models = models
        self.lock = threading.Lock()
        self.board = chess.Board()
        syz_dir = os.path.join(HERE, "..", "syzygy")
        self.tb = chess.syzygy.open_tablebase(syz_dir) if os.path.isdir(syz_dir) else None
        self.search = None
        self.load_model(models[0][1])

    def load_model(self, path):
        with self.lock:
            self.net, _ = N.load(path)
            big = self.net.d >= 256
            picks = 64 if big else 512
            self.search = Search(self.net, nodes=200_000, picks=picks, merge=False, hurry=0.03, drawish=0.03)
            if big:
                try:
                    v2_dir = os.path.join(HERE, "v2")
                    if v2_dir not in sys.path:
                        sys.path.insert(1, v2_dir)
                    from fast import FastNet, sample
                    from whole import attach
                    attach(self.search, FastNet(self.net, sample()))
                except Exception as e:
                    print(f"[warn] FastNet/CUDA graph fallback ({e}); using standard GPU search", flush=True)
            st = torch.frombuffer(bytearray(ref.encode(chess.Board().fen())[0]), dtype=torch.int8).view(1, 70).cuda()
            self.search.run(st, nodes=4_000)

    def state_json(self):
        return {"fen": self.board.fen(), "turn": "w" if self.board.turn else "b",
                "legal": [m.uci() for m in self.board.legal_moves],
                "over": self.board.result() if self.board.is_game_over() else None}

    def think(self, secs=1.0):
        with self.lock:
            b = self.board
            if b.is_game_over():
                return {"best": None}
            if self.tb and chess.popcount(b.occupied) <= 5 and not b.castling_rights:
                best = None
                for m in b.legal_moves:
                    zero = b.is_zeroing(m); b.push(m)
                    try:
                        key = (3, 0) if b.is_checkmate() else (-self.tb.probe_wdl(b), abs(self.tb.probe_dtz(b)))
                        if key[0] != 3:
                            w, d = key
                            w = 0 if b.is_repetition(2) and w > 0 else w
                            key = (w, -(0 if zero else d) if w > 0 else (0 if zero else d))
                    except KeyError:
                        key = None
                    b.pop()
                    if key and (best is None or key > best[0]):
                        best = (key, m)
                if best:
                    w = best[0][0]
                    wdl = [1000, 0, 0] if w > 0 else ([0, 1000, 0] if w == 0 else [0, 0, 1000])
                    return {"best": best[1].uci(), "cp": {3: 20000, 2: 10000, -2: -10000}.get(w, 0),
                            "wdl": wdl, "nodes": 1, "nps": 1, "depth": 1, "pv": best[1].uci() + " (Syzygy)"}
            past, c = [], b.copy()
            while c.move_stack and c.halfmove_clock > 0:
                c.pop(); past.append((ref.encode(c.fen())[0], int(c.turn != b.turn)))
            st = torch.frombuffer(bytearray(ref.encode(b.fen())[0]), dtype=torch.int8).view(1, 70).cuda()
            r = self.search.run(st, [past], seconds=secs).report()
            black = b.turn == chess.BLACK
            pv = ref.line_names(r["line"], black)
            v = max(-0.9999, min(0.9999, r["value"]))
            cp = round(math.log((1 + v) / (1 - v)) / ref.CP)
            w, l = (1 - r["draw"] + v) / 2, (1 - r["draw"] - v) / 2
            wdl = [max(0, round(1000 * x)) for x in (w, r["draw"], l)]
            return {"best": pv[0] if pv else next(b.legal_moves).uci(), "cp": cp, "wdl": wdl,
                    "nodes": r["nodes"], "nps": round(r["nodes"] / max(1e-3, r["seconds"])),
                    "depth": max(1, len(pv)), "pv": " ".join(pv[:8])}


def discover_models():
    root = os.path.join(HERE, "..", "runs")
    found = []
    p384 = os.path.join(root, "v2_probe", "384x8.pt")
    if os.path.exists(p384):
        found.append(("V2 Big Brain (384x8, ~2270)", p384))
    gens = sorted(glob.glob(os.path.join(root, "main", "gen_*.pt")))
    if gens:
        found.append((f"V1 ({os.path.basename(gens[-1])}, ~2117)", gens[-1]))
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8051)
    args = ap.parse_args()
    models = discover_models()
    if not models:
        raise SystemExit("No models found in runs/")
    eng = LiveEngine(models)
    opts = "".join(f'<option value="{p}">{nm}</option>' for nm, p in models)
    page = HTML.replace("__MODELS__", opts).encode("utf-8")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *a): pass
        def send_json(self, obj):
            b = json.dumps(obj).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", len(b)); self.end_headers(); self.wfile.write(b)
        def do_GET(self):
            self.send_response(200); self.send_header("Content-Type", "text/html; charset=utf-8"); self.send_header("Content-Length", len(page)); self.end_headers(); self.wfile.write(page)
        def do_POST(self):
            n = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(n) or b"{}")
            if self.path == "/api/reset":
                with eng.lock: eng.board = chess.Board()
                self.send_json(eng.state_json())
            elif self.path == "/api/undo":
                with eng.lock:
                    if eng.board.move_stack: eng.board.pop()
                self.send_json(eng.state_json())
            elif self.path == "/api/fen":
                with eng.lock: eng.board = chess.Board(body["fen"].strip())
                self.send_json(eng.state_json())
            elif self.path == "/api/push":
                with eng.lock: eng.board.push_uci(body["uci"])
                self.send_json(eng.state_json())
            elif self.path == "/api/think":
                self.send_json(eng.think(float(body.get("secs", 1.0))))
            elif self.path == "/api/model":
                eng.load_model(body["path"]); self.send_json({"ok": True})

    print(f"SUNDER Live Board listening on http://localhost:{args.port} (and http://100.73.177.8:{args.port})", flush=True)
    ThreadingHTTPServer((args.host, args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
