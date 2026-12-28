#!/usr/bin/env python3
"""Stroke Budget: pen-trajectory augmentation selection on UCI pendigits.

Authored by Claude Code. Python 3.12, standard library only.
Dataset: Alpaydin & Alimoglu, doi:10.24432/C5MG6K, CC BY 4.0
https://archive.ics.uci.edu/dataset/81
Usage: python3 app.py --bench [BUDGET] | python3 app.py PORT
Reads pendigits.tra / pendigits.tes next to this file. Never writes, never
touches the network except to listen on 127.0.0.1.
"""
import base64
import hashlib
import json
import math
import os
import random
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlsplit

HERE = os.path.dirname(os.path.abspath(__file__))
NC, D = 10, 31                      # classes; features = 16 coords + 14 deltas + bias
MAX_ROWS, MAX_BYTES = 800, 80 * 1024
PER_TRAIN, PER_TEST, VAL_PER_CLASS = 80, 40, 20
LAMBDA_PER_ROW = 0.002              # fixed ridge strength (never tuned)
# Predeclared order, baseline FIRST: (name, augmented copies, max rotation deg, jitter sigma).
# The fit budget B (1..4) is the TOTAL number of fit() calls and uses CANDS[:B]; the
# unaugmented baseline (0 copies) is candidate 1, is trained exactly once, is eligible to
# win, and wins ties because ties resolve to the earliest candidate.
CANDS = (("baseline", 0, 0.0, 0.0), ("rotation", 1, 12.0, 0.0),
         ("jitter", 1, 0.0, 3.0), ("combined", 1, 12.0, 3.0))
VAL = dict(seed=1001, deg=10.0, sigma=2.5)    # fixed validation perturbation
TEST = dict(seed=2002, deg=10.0, sigma=2.5)   # disjoint seed from validation
STRESS = (("rot25", 3001, dict(deg=25.0)), ("noise6", 3002, dict(sigma=6.0)),
          ("squash_shift", 3003, dict(sx=0.6, sy=0.7, dx=12.0, dy=-12.0)),
          ("rot20_noise5", 3004, dict(deg=20.0, sigma=5.0)))
CAVEATS = ["Perturbations and stress transforms are artificial; they are not real writer variation.",
           "Coordinates are clipped to 0..100 after transforms; clip% shows how much distortion was truncated.",
           "Samples are 8 ordered points resampled from the pen path; pen lifts are unknown and not assumed.",
           "Small subset (600 fit / 200 validation / 400 test); differences of a few points are within noise."]


def parse_csv(text):
    rows = []
    for n, line in enumerate(text.replace("\r\n", "\n").replace("\r", "\n").split("\n"), 1):
        if not line.strip():
            continue
        parts = [p.strip() for p in line.split(",")]
        if len(parts) != 17:
            raise ValueError(f"line {n}: expected 17 comma-separated integers")
        if not all(re.fullmatch(r"[0-9]{1,3}", p) for p in parts):
            raise ValueError(f"line {n}: fields must be non-negative integers")
        v = tuple(int(p) for p in parts)
        if max(v[:16]) > 100 or v[16] > 9:
            raise ValueError(f"line {n}: coordinate must be 0..100 and label 0..9")
        rows.append(v)
    if not rows:
        raise ValueError("no rows")
    return rows


def canon(rows):
    return "\n".join(",".join(str(int(v)) for v in r) for r in rows) + "\n"


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def load_pool(d=HERE):
    seen, out = set(), []
    for name, per in (("pendigits.tra", PER_TRAIN), ("pendigits.tes", PER_TEST)):
        try:
            with open(os.path.join(d, name), "rb") as f:
                rows = parse_csv(f.read().decode("utf-8"))
        except OSError as e:
            raise RuntimeError(f"cannot read {name} in {d}: {e.strerror}")
        cnt, kept = [0] * NC, []
        for r in rows:
            if cnt[r[16]] >= per or r[:16] in seen:
                continue
            seen.add(r[:16])
            cnt[r[16]] += 1
            kept.append(r)
        if min(cnt) < per:
            raise RuntimeError(f"{name}: fewer than {per} unique rows for some class")
        out.append(kept)
    return out


def split(train):
    rng, val = random.Random("split-v1"), set()
    for c in range(NC):
        ids = [i for i, r in enumerate(train) if r[16] == c]
        rng.shuffle(ids)
        val.update(ids[:VAL_PER_CLASS])
    return ([r for i, r in enumerate(train) if i not in val],
            [r for i, r in enumerate(train) if i in val])


def perturb(rows, seed, deg=0.0, sigma=0.0, sx=1.0, sy=1.0, dx=0.0, dy=0.0):
    """Rotate about (50,50), scale, shift, jitter, clip. Returns (rows, clipped fraction)."""
    rng, out, clipped = random.Random(seed), [], 0
    for r in rows:
        a = math.radians(rng.uniform(-deg, deg)) if deg else 0.0
        ca, sa = math.cos(a), math.sin(a)
        pts = []
        for k in range(8):
            x, y = (r[2 * k] - 50.0) * sx, (r[2 * k + 1] - 50.0) * sy
            x, y = x * ca - y * sa + 50.0 + dx, x * sa + y * ca + 50.0 + dy
            if sigma:
                x += rng.gauss(0, sigma)
                y += rng.gauss(0, sigma)
            cx, cy = min(100.0, max(0.0, x)), min(100.0, max(0.0, y))
            clipped += (cx != x) + (cy != y)
            pts += [cx, cy]
        out.append(tuple(pts) + (r[16],))
    return out, clipped / (16 * len(rows))


def feat(r):
    v = [r[i] / 100 - 0.5 for i in range(16)]
    return v + [v[i + 2] - v[i] for i in range(14)] + [1.0]


def solve(A, B):
    n = len(A)
    M = [A[i][:] + B[i][:] for i in range(n)]
    for c in range(n):
        p = max(range(c, n), key=lambda i: abs(M[i][c]))
        M[c], M[p] = M[p], M[c]
        piv = M[c][c]
        M[c] = [v / piv for v in M[c]]
        for i in range(n):
            f = M[i][c]
            if i != c and f:
                M[i] = [a - f * b for a, b in zip(M[i], M[c])]
    return [row[n:] for row in M]


def fit(rows):
    """Multiclass ridge via normal equations (X'X + lam I) W = X'Y, one-hot Y."""
    A = [[0.0] * D for _ in range(D)]
    B = [[0.0] * NC for _ in range(D)]
    for r in rows:
        x, c = feat(r), int(r[16])
        for i in range(D):
            Ai, xi = A[i], x[i]
            Ai[i:] = [a + xi * b for a, b in zip(Ai[i:], x[i:])]
            B[i][c] += xi
    lam = LAMBDA_PER_ROW * len(rows)
    for i in range(D):
        for j in range(i):
            A[i][j] = A[j][i]
        if i < D - 1:
            A[i][i] += lam
    return solve(A, B)


def predict(W, rows):
    cols = [[W[i][c] for i in range(D)] for c in range(NC)]
    out = []
    for r in rows:
        x = feat(r)
        s = [math.sumprod(x, col) for col in cols]
        out.append(max(range(NC), key=s.__getitem__))
    return out


def metrics(y, p):
    tot, ok = [0] * NC, [0] * NC
    for a, b in zip(y, p):
        tot[a] += 1
        ok[a] += a == b
    rec = [ok[c] / tot[c] for c in range(NC) if tot[c]]
    return {"acc": sum(ok) / len(y), "bacc": sum(rec) / len(rec)}


def argbest(vals):
    """Index of the maximum; ties resolve to the earliest (predeclared) candidate."""
    best = 0
    for i, v in enumerate(vals):
        if v > vals[best]:
            best = i
    return best


def sign_p(wins, losses):
    n, k = wins + losses, min(wins, losses)
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def validate_holdout(text, train_keys):
    rows = parse_csv(text)
    if len(rows) > MAX_ROWS:
        raise ValueError(f"at most {MAX_ROWS} rows allowed")
    keys = [r[:16] for r in rows]
    if len(set(keys)) != len(keys):
        raise ValueError("duplicate rows in holdout")
    if any(k in train_keys for k in keys):
        raise ValueError("holdout overlaps training pool")
    if {r[16] for r in rows} != set(range(NC)):
        raise ValueError("holdout is missing one or more classes")
    return rows


def r4(x):
    return round(x, 4)


class Engine:
    def __init__(self, d=HERE):
        self.train, self.test = load_pool(d)
        self.train_keys = {r[:16] for r in self.train}
        self.lock, self.cache = threading.Lock(), {}

    def select(self, budget):
        """Uses ONLY fit/validation rows. Result is frozen and cached per budget."""
        if budget not in (1, 2, 3, 4):
            raise ValueError("budget must be 1..4")
        with self.lock:
            if budget in self.cache:
                return self.cache[budget]
            fit_rows, val_rows = split(self.train)
            yv = [r[16] for r in val_rows]
            vpert, _ = perturb(val_rows, **VAL)
            work = {"fits": 0, "rows": 0}

            def run(rows):
                work["fits"] += 1
                work["rows"] += len(rows)
                return fit(rows)

            def score(W):
                c = metrics(yv, predict(W, val_rows))["bacc"]
                p = metrics(yv, predict(W, vpert))["bacc"]
                return c, p, (c + p) / 2

            cands, models = [], []
            for name, copies, deg, sigma in CANDS[:budget]:
                aug = list(fit_rows)
                for k in range(copies):
                    aug += perturb(fit_rows, seed=f"aug|{name}|{k}", deg=deg, sigma=sigma)[0]
                W = run(aug)
                c, p, o = score(W)
                cands.append({"name": name, "copies": copies, "deg": deg, "sigma": sigma,
                              "clean": c, "perturbed": p, "objective": o, "rows": len(aug)})
                models.append(W)
            base = models[0]               # baseline: first candidate, fit exactly once
            bs = (cands[0]["clean"], cands[0]["perturbed"], cands[0]["objective"])
            i = argbest([c["objective"] for c in cands])
            hashes = {"fit": sha(canon(fit_rows)), "val": sha(canon(val_rows))}
            sh = sha(json.dumps([budget, hashes, bs, [[c["name"], c["clean"], c["perturbed"]] for c in cands],
                                 cands[i]["name"]], sort_keys=True))
            work["mults"] = work["rows"] * (D * (D + 1) // 2 + D) + work["fits"] * D ** 3
            view = {"frozen": True, "hash": sh, "winner": cands[i]["name"],
                    "objective": "mean(clean validation balanced accuracy, perturbed validation balanced accuracy)",
                    "val_perturbation": VAL, "ridge_lambda_per_row": LAMBDA_PER_ROW,
                    "baseline": {"clean": r4(bs[0]), "perturbed": r4(bs[1]), "objective": r4(bs[2])},
                    "candidates": [{k: (r4(v) if isinstance(v, float) and k in ("clean", "perturbed", "objective") else v)
                                    for k, v in c.items()} for c in cands],
                    "work": work}
            sel = {"view": view, "base": base, "win": models[i], "hashes": hashes,
                   "sizes": {"fit": len(fit_rows), "val": len(val_rows)}}
            self.cache[budget] = sel
            return sel

    def run(self, budget, csv=None):
        sel = self.select(budget)          # frozen before any holdout is read
        if csv is None:
            test, src = self.test, "bundled"
        else:
            test, src = validate_holdout(csv, self.train_keys), "upload"
        hashes = dict(sel["hashes"], test=sha(canon(test)))
        return {"app": "stroke-budget", "authored_by": "Claude Code", "budget": budget,
                "dataset": "UCI Pen-Based Recognition of Handwritten Digits, Alpaydin & Alimoglu, "
                           "doi:10.24432/C5MG6K, CC BY 4.0",
                "data": {"fit": sel["sizes"]["fit"], "val": sel["sizes"]["val"], "test": len(test),
                         "test_source": src, "hashes": hashes},
                "selection": sel["view"], "test": evaluate(sel, test), "caveats": CAVEATS}


def evaluate(sel, test):
    y = [r[16] for r in test]
    sets = [("clean", "clean", test, 0.0)]
    p, cf = perturb(test, **TEST)
    sets.append(("perturbed", "perturbed", p, cf))
    for n, s, kw in STRESS:
        q, cf = perturb(test, seed=s, **kw)
        sets.append((n, "stress", q, cf))
    conds, clean = [], None
    for n, kind, rows, cf in sets:
        pb, pw = predict(sel["base"], rows), predict(sel["win"], rows)
        w = sum(a != t and b == t for a, b, t in zip(pb, pw, y))
        l = sum(a == t and b != t for a, b, t in zip(pb, pw, y))
        mb, mw = metrics(y, pb), metrics(y, pw)
        conds.append({"name": n, "kind": kind, "clip_frac": r4(cf),
                      "baseline": {k: r4(v) for k, v in mb.items()},
                      "winner": {k: r4(v) for k, v in mw.items()},
                      "wins": w, "losses": l, "sign_p": r4(sign_p(w, l))})
        if n == "clean":
            clean = (pb, pw)
    classes = []
    for c in range(NC):
        idx = [i for i, t in enumerate(y) if t == c]
        ex = [{"index": i, "true": c, "baseline": clean[0][i], "winner": clean[1][i],
               "pts": list(test[i][:16])} for i in idx if clean[1][i] != c][:2]
        classes.append({"cls": c, "n": len(idx),
                        "baseline_errors": sum(clean[0][i] != c for i in idx),
                        "winner_errors": sum(clean[1][i] != c for i in idx), "examples": ex})
    return {"conditions": conds, "classes": classes}


def parse_budget(qs):
    q = parse_qs(qs, keep_blank_values=True)
    if set(q) - {"budget"} or len(q.get("budget", [])) > 1:
        raise ValueError("unknown or repeated query parameter")
    v = q.get("budget", ["4"])[0]
    if not re.fullmatch(r"[1-4]", v):
        raise ValueError("budget must be an integer 1..4")
    return int(v)


_CSS = """*{box-sizing:border-box}body{margin:0;font:15px/1.4 system-ui,sans-serif;background:#f6f7f9;color:#1b1f24;overflow-x:hidden}
main{max-width:1100px;margin:0 auto;padding:10px;min-width:0}h1{font-size:1.4rem;margin:.2em 0}h2{font-size:1.1rem;margin:.8em 0 .3em}
.note,p{overflow-wrap:anywhere;margin:.3em 0}.ctl{display:flex;flex-wrap:wrap;gap:8px;align-items:end;background:#fff;border:1px solid #d0d5dd;border-radius:8px;padding:8px}
label{display:flex;flex-direction:column;gap:2px;min-width:0;max-width:100%}input,select,button{font:inherit;max-width:100%}button{padding:6px 10px}
.tw{overflow-x:auto;max-width:100%}table{border-collapse:collapse;font-size:.85rem}th,td{border:1px solid #d0d5dd;padding:3px 6px;text-align:left;overflow-wrap:anywhere;background:#fff}
td{max-width:70vw}#out.stale{opacity:.5}#status{font-weight:600}.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,130px),1fr));gap:8px}
.g figure{margin:0;background:#fff;border:1px solid #d0d5dd;border-radius:6px;padding:4px;min-width:0}figcaption{font-size:.75rem;overflow-wrap:anywhere}svg{width:100%;height:auto;display:block}"""

_JS = """"use strict";
const $=id=>document.getElementById(id),NS="http://www.w3.org/2000/svg";
let seq=0,current=null,csv=null;
function el(t,x,c){const e=document.createElement(t);if(x!==undefined)e.textContent=String(x);if(c)e.className=c;return e}
function table(h,rows){const w=el("div",undefined,"tw"),t=el("table"),r0=el("tr");h.forEach(x=>r0.append(el("th",x)));t.append(r0);
rows.forEach(r=>{const tr=el("tr");r.forEach(c=>tr.append(el("td",c)));t.append(tr)});w.append(t);return w}
const pct=x=>(100*x).toFixed(1)+"%";
function sec(o,t,kids){const s=el("section");s.append(el("h2",t),...kids);o.append(s)}
function ns(t,a){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,String(a[k]));return e}
function draw(x){const s=ns("svg",{viewBox:"-8 -8 116 116",role:"img","aria-label":"Ordered pen samples, true digit "+x.true+", predicted "+x.winner});
const p=[];for(let k=0;k<8;k++)p.push([x.pts[2*k],100-x.pts[2*k+1]]);
s.append(ns("rect",{x:0,y:0,width:100,height:100,fill:"#fafafa",stroke:"#ccd"}));
s.append(ns("polyline",{points:p.map(q=>q.join(",")).join(" "),fill:"none",stroke:"#9ab","stroke-dasharray":"3 3"}));
p.forEach((q,k)=>{s.append(ns("circle",{cx:q[0],cy:q[1],r:3,fill:k?"#27a":"#c33"}));
const t=ns("text",{x:q[0]+3,y:q[1]-3,"font-size":8});t.textContent=String(k+1);s.append(t)});return s}
function render(r){const o=$("out"),s=r.selection;o.replaceChildren();
sec(o,"Frozen selection",[el("p","Winner: "+s.winner+" | total fit budget "+r.budget+" (baseline included) | frozen before any test data was read"),
el("p","Fit work: "+s.work.fits+" fits, "+s.work.rows+" rows, about "+s.work.mults+" multiply-adds. Objective: "+s.objective),
table(["Item","Value"],[["selection hash",s.hash],["fit hash",r.data.hashes.fit],["validation hash",r.data.hashes.val],
["test hash ("+r.data.test_source+", "+r.data.test+" rows)",r.data.hashes.test]])]);
sec(o,"Validation (selection only; baseline is candidate 1 and wins ties)",[table(["Model","Copies","Rot deg","Jitter","Clean","Perturbed","Objective","Rows"],
s.candidates.map(c=>[c.name+(c.name===s.winner?" (winner)":""),c.copies,c.deg,c.sigma,pct(c.clean),pct(c.perturbed),pct(c.objective),c.rows]))]);
sec(o,"Untouched test: baseline vs winner",[table(["Condition","Kind","Clip","Base acc","Base bal","Win acc","Win bal","Wins","Losses","Sign p"],
r.test.conditions.map(c=>[c.name,c.kind,pct(c.clip_frac),pct(c.baseline.acc),pct(c.baseline.bacc),pct(c.winner.acc),pct(c.winner.bacc),c.wins,c.losses,c.sign_p])),
el("p","Wins: baseline wrong and winner right. Losses: the reverse. Stress rows are artificial.")]);
sec(o,"Per-class clean test errors",[table(["Digit","n","Baseline errors","Winner errors"],r.test.classes.map(c=>[c.cls,c.n,c.baseline_errors,c.winner_errors]))]);
const g=el("div",undefined,"g");r.test.classes.forEach(c=>c.examples.forEach(x=>{const f=el("figure");f.append(draw(x),
el("figcaption","#"+x.index+" true "+x.true+", winner "+x.winner+", baseline "+x.baseline));g.append(f)}));
sec(o,"Winner failures (ordered samples; dashed link = order only, no pen-lift assumption; red = first)",[g]);
sec(o,"Caveats",r.caveats.map(x=>el("p",x)))}
async function load(){const my=++seq,bd=$("budget").value;current=null;$("export").disabled=true;$("out").className="stale";
$("status").textContent="Running...";
try{const res=csv===null?await fetch("/api/demo?budget="+bd):await fetch("/api/evaluate?budget="+bd,{method:"POST",headers:{"Content-Type":"text/plain"},body:csv});
const j=await res.json();if(my!==seq)return;if(!res.ok)throw new Error(j.error||("HTTP "+res.status));
current=j;render(j);$("out").className="";$("export").disabled=false;$("status").textContent="Done: budget "+bd+", holdout "+j.data.test_source}
catch(e){if(my===seq)$("status").textContent="Error: "+e.message}}
$("budget").addEventListener("change",load);
$("clear").addEventListener("click",()=>{csv=null;$("file").value="";load()});
$("file").addEventListener("change",async()=>{const f=$("file").files[0];if(!f)return;
if(f.size>81920){++seq;current=null;$("export").disabled=true;$("status").textContent="Error: file exceeds 80 KiB";return}
csv=await f.text();load()});
$("export").addEventListener("click",()=>{if(!current)return;const u=URL.createObjectURL(new Blob([JSON.stringify(current,null,1)],{type:"application/json"})),a=document.createElement("a");
a.href=u;a.download="stroke-budget-result.json";document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),1000)});
load();"""


def _h(s):
    return "'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() + "'"


CSP = (f"default-src 'none'; script-src {_h(_JS)}; style-src {_h(_CSS)}; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
PAGE = ("""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stroke Budget</title><style>""" + _CSS + """</style></head><body><main><h1>Stroke Budget</h1>
<p class="note">Pen-trajectory augmentation selection on UCI Pen-Based Recognition of Handwritten Digits (Alpaydin &amp; Alimoglu, doi:10.24432/C5MG6K, CC BY 4.0). Authored by Claude Code. Selection uses fit/validation data only; the test set is evaluated after freezing.</p>
<section class="ctl"><label>Total fit budget (baseline included)<select id="budget"><option>1</option><option>2</option><option>3</option><option selected>4</option></select></label>
<label>Replacement holdout CSV (max 800 rows, 80 KiB)<input id="file" type="file" accept=".csv,.txt,text/plain"></label>
<button id="clear" type="button">Use bundled test</button><button id="export" type="button" disabled>Export JSON</button></section>
<p id="status" role="status" aria-live="polite">Loading demo...</p><div id="out"></div></main><script>""" + _JS + "</script></body></html>").encode()


def make_handler(engine):
    class H(BaseHTTPRequestHandler):
        server_version, sys_version = "StrokeBudget", ""

        def log_message(self, *a):
            pass

        def _send(self, code, body, ctype):
            self.send_response(code)
            for k, v in (("Content-Type", ctype), ("Content-Length", str(len(body))), ("Cache-Control", "no-store"),
                         ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
                         ("Content-Security-Policy", CSP), ("Connection", "close")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _err(self, code, msg):
            self._send(code, json.dumps({"error": msg}).encode(), "application/json")

        def _host_ok(self):
            port = self.server.server_address[1]
            return self.headers.get("Host", "") in (f"127.0.0.1:{port}", f"localhost:{port}")

        def _go(self, qs, csv):
            try:
                b = parse_budget(qs)
                res = engine.run(b, csv)
            except ValueError as e:
                return self._err(400, str(e))
            except Exception:
                return self._err(500, "internal error")
            self._send(200, json.dumps(res, separators=(",", ":")).encode(), "application/json")

        def do_GET(self):
            if not self._host_ok():
                return self._err(403, "bad host")
            u = urlsplit(self.path)
            if u.path == "/":
                return self._send(200, PAGE, "text/html; charset=utf-8")
            if u.path == "/api/demo":
                return self._go(u.query, None)
            self._err(404, "not found")

        def do_POST(self):
            if not self._host_ok():
                return self._err(403, "bad host")
            u = urlsplit(self.path)
            if u.path != "/api/evaluate":
                return self._err(404, "not found")
            n = self.headers.get("Content-Length", "")
            if not re.fullmatch(r"[0-9]{1,9}", n):
                return self._err(411, "Content-Length required")
            if int(n) > MAX_BYTES:
                return self._err(413, "body exceeds 80 KiB")
            if not self.headers.get("Content-Type", "").lower().startswith("text/plain"):
                return self._err(415, "Content-Type must be text/plain")
            raw = self.rfile.read(int(n))
            try:
                text = raw.decode("utf-8")
            except UnicodeDecodeError:
                return self._err(400, "body is not valid UTF-8")
            self._go(u.query, text if text.strip() else None)
    return H


def make_server(engine, port):
    return HTTPServer(("127.0.0.1", port), make_handler(engine))


def bench(engine, budget=4):
    t0 = time.perf_counter()
    r = engine.run(budget)
    t = {c["name"]: [c["baseline"]["bacc"], c["winner"]["bacc"]] for c in r["test"]["conditions"]}
    return json.dumps({"bench": "stroke-budget", "budget": budget, "seconds": round(time.perf_counter() - t0, 3),
                       "winner": r["selection"]["winner"], "work": r["selection"]["work"],
                       "hashes": dict(r["data"]["hashes"], selection=r["selection"]["hash"]),
                       "test_bacc_base_win": t}, separators=(",", ":"))


def main(argv):
    usage = "usage: app.py --bench [1-4] | app.py PORT"
    try:
        if argv[:1] == ["--bench"] and len(argv) <= 2:
            b = 4
            if len(argv) == 2:
                b = parse_budget("budget=" + argv[1])
            print(bench(Engine(), b))
            return 0
        if len(argv) == 1 and re.fullmatch(r"[0-9]{1,5}", argv[0]) and 1 <= int(argv[0]) <= 65535:
            srv = make_server(Engine(), int(argv[0]))
            print(f"serving http://127.0.0.1:{argv[0]}/", flush=True)
            try:
                srv.serve_forever()
            except KeyboardInterrupt:
                pass
            finally:
                srv.server_close()
            return 0
    except (RuntimeError, ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    print(usage, file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
