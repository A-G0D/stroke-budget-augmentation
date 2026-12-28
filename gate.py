#!/usr/bin/env python3
"""Stroke Budget Gate: multi-trial augmentation selection with a frozen refit, exportable model.

Authored by Claude Code. Python 3.12, standard library only; imports app.py unchanged.
Dataset: Alpaydin & Alimoglu, doi:10.24432/C5MG6K, CC BY 4.0 (https://archive.ics.uci.edu/dataset/81)
Usage: python3 gate.py PORT | python3 gate.py --bench
Reads pendigits.tra/.tes via app.load_pool. Never writes files, makes no outbound requests,
listens on 127.0.0.1 only.
"""
import base64
import hashlib
import json
import random
import re
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import urlsplit

import app
import predict

TRIALS = 3
SPLIT_SEEDS = tuple(f"gate-split|{t}" for t in range(TRIALS))
VAL_SEEDS = (7101, 7102, 7103)
DATASET = ("UCI Pen-Based Recognition of Handwritten Digits, Alpaydin & Alimoglu, "
           "doi:10.24432/C5MG6K, CC BY 4.0")
CAVEATS = [
    "The 3 trials re-split the same 800-row bundled train pool; they are repeated resamples, not independent populations.",
    "Clean, perturbed and stress conditions reuse the same 400 test rows; sign-test p-values assume exchangeable rows and are descriptive only.",
    "Perturbations and stress transforms are synthetic, not real writer variation. Clipping to 0..100 is reported as clip%.",
    "Timings are single-process wall-clock and include augmentation, fit and validation scoring.",
    "The model integrity digest detects accidental change or tampering without re-hashing; it is not a signature or authentication.",
    "Differences of a few points on 400 rows are within noise."]


def aug_seed(t, name, k):
    return f"gate-aug|{t}|{name}|{k}"


def final_seed(name, k):
    return f"gate-final|{name}|{k}"


def seed_plan():
    s = list(SPLIT_SEEDS) + list(VAL_SEEDS)
    for t in range(TRIALS):
        for n, cp, _, _ in app.CANDS:
            s += [aug_seed(t, n, k) for k in range(cp)]
    for n, cp, _, _ in app.CANDS:
        s += [final_seed(n, k) for k in range(cp)]
    return s + [app.VAL["seed"], app.TEST["seed"]] + [x[1] for x in app.STRESS]


def split(train, seed):
    rng, val = random.Random(seed), set()
    for c in range(app.NC):
        ids = [i for i, r in enumerate(train) if r[16] == c]
        rng.shuffle(ids)
        val.update(ids[:app.VAL_PER_CLASS])
    return ([r for i, r in enumerate(train) if i not in val],
            [r for i, r in enumerate(train) if i in val])


def scores(W, rows):
    cols = [[W[i][c] for i in range(app.D)] for c in range(app.NC)]
    return [[app.math.sumprod(app.feat(r), col) for col in cols] for r in rows]


def label(s):
    return max(range(app.NC), key=s.__getitem__)


def pick(means):
    return app.argbest(means)          # earliest (baseline) wins ties


def select(train):
    """Uses ONLY train rows. Returns frozen selection record."""
    th = app.sha(app.canon(train))
    trials, fits = [], 0
    for t in range(TRIALS):
        fr, va = split(train, SPLIT_SEEDS[t])
        yv = [r[16] for r in va]
        vp, _ = app.perturb(va, seed=VAL_SEEDS[t], deg=app.VAL["deg"], sigma=app.VAL["sigma"])
        cs, nrows, sec = [], 0, 0.0
        for name, copies, deg, sigma in app.CANDS:
            t0 = time.perf_counter()
            aug = list(fr)
            for k in range(copies):
                aug += app.perturb(fr, seed=aug_seed(t, name, k), deg=deg, sigma=sigma)[0]
            W = app.fit(aug)
            fits += 1
            c = app.metrics(yv, app.predict(W, va))["bacc"]
            p = app.metrics(yv, app.predict(W, vp))["bacc"]
            sec += time.perf_counter() - t0
            nrows += len(aug)
            cs.append({"name": name, "clean": c, "perturbed": p, "objective": (c + p) / 2, "rows": len(aug),
                       "cum_fits": len(cs) + 1, "cum_rows": nrows, "cum_seconds": round(sec, 4)})
        trials.append({"trial": t, "split_seed": SPLIT_SEEDS[t], "val_seed": VAL_SEEDS[t],
                       "fit_n": len(fr), "val_n": len(va), "candidates": cs})
    n = len(app.CANDS)
    means = [sum(tr["candidates"][i]["objective"] for tr in trials) / TRIALS for i in range(n)]
    w = pick(means)
    curve = []
    for k in range(1, n + 1):
        j = pick(means[:k])
        curve.append({"prefix": k, "fits": TRIALS * k, "best": app.CANDS[j][0], "mean_objective": means[j],
                      "rows": sum(tr["candidates"][k - 1]["cum_rows"] for tr in trials),
                      "seconds": round(sum(tr["candidates"][k - 1]["cum_seconds"] for tr in trials), 4)})
    core = [[[c["name"], c["clean"], c["perturbed"], c["rows"]] for c in tr["candidates"]] for tr in trials]
    h = app.sha(json.dumps({"train": th, "trials": core, "means": means, "winner": app.CANDS[w][0],
                            "split": SPLIT_SEEDS, "val": VAL_SEEDS}, sort_keys=True))
    return {"frozen": True, "hash": h, "train_hash": th, "index": w, "winner": app.CANDS[w][0], "means": means,
            "objective": "mean over trials of mean(clean val bacc, perturbed val bacc); baseline wins ties",
            "trials": trials, "curve": curve, "fits": fits}


def refit(train, i):
    cnt = [0]

    def build(j):
        n, cp, dg, sg = app.CANDS[j]
        rows = list(train)
        for k in range(cp):
            rows += app.perturb(train, seed=final_seed(n, k), deg=dg, sigma=sg)[0]
        cnt[0] += 1
        return app.fit(rows), len(rows)
    W, n = build(i)
    B = W if i == 0 else build(0)[0]
    return {"winner": W, "baseline": B, "fits": cnt[0], "rows": n}


def conditions():
    c = [("clean", "clean", None, {}),
         ("perturbed", "perturbed", app.TEST["seed"], {"deg": app.TEST["deg"], "sigma": app.TEST["sigma"]})]
    return c + [(n, "stress", s, kw) for n, s, kw in app.STRESS]


def confusion(y, p):
    m = [[0] * app.NC for _ in range(app.NC)]
    for a, b in zip(y, p):
        m[a][b] += 1
    return m


def evaluate(W, B, test):
    y, out = [r[16] for r in test], []
    for name, kind, seed, kw in conditions():
        rows, cf = (test, 0.0) if seed is None else app.perturb(test, seed=seed, **kw)
        sw, sb = scores(W, rows), scores(B, rows)
        pw, pb = [label(s) for s in sw], [label(s) for s in sb]
        wins = sum(a != t and b == t for a, b, t in zip(pb, pw, y))
        loss = sum(a == t and b != t for a, b, t in zip(pb, pw, y))
        errs = sorted(((sw[i][pw[i]] - sw[i][y[i]], i) for i in range(len(y)) if pw[i] != y[i]),
                      key=lambda e: (-e[0], e[1]))
        out.append({"name": name, "kind": kind, "clip_frac": app.r4(cf),
                    "baseline": {k: app.r4(v) for k, v in app.metrics(y, pb).items()},
                    "winner": {k: app.r4(v) for k, v in app.metrics(y, pw).items()},
                    "wins": wins, "losses": loss, "sign_p": app.r4(app.sign_p(wins, loss)),
                    "confusion": {"baseline": confusion(y, pb), "winner": confusion(y, pw)},
                    "n_errors": len(errs),
                    "errors": [{"i": i, "t": y[i], "p": pw[i], "b": pb[i], "m": round(m, 4),
                                "pts": [round(v, 1) for v in rows[i][:16]]} for m, i in errs]})
    return out


def build_model(W, sel):
    cfg = {"candidates": [list(c) for c in app.CANDS], "trials": TRIALS, "split_seeds": list(SPLIT_SEEDS),
           "val_seeds": list(VAL_SEEDS), "val_noise": {"deg": app.VAL["deg"], "sigma": app.VAL["sigma"]},
           "final_seed_prefix": "gate-final", "ridge_lambda_per_row": app.LAMBDA_PER_ROW,
           "winner": sel["winner"], "selection_hash": sel["hash"]}
    doc = {"format": predict.FORMAT, "authored_by": "Claude Code", "dataset": DATASET, "license": "CC BY 4.0",
           "feature_contract": predict.CONTRACT, "weights": W, "config": cfg,
           "hashes": {"train": sel["train_hash"], "config": predict.sha(predict.canon(cfg)),
                      "weights": predict.sha(predict.canon(W))}}
    doc["integrity"] = {"alg": "sha256", "digest": predict.digest(doc)}
    return doc


def run(train, test):
    t0 = time.perf_counter()
    sel = select(train)                      # frozen: no test data exists in this call
    fin = refit(train, sel["index"])         # fixed fresh seeds, all train rows
    model = build_model(fin["winner"], sel)  # still no test data
    conds = evaluate(fin["winner"], fin["baseline"], test)   # first test contact
    mj = json.dumps(model, indent=1, allow_nan=False)   # exact text the browser will download
    W2, _ = predict.parse_model(mj)
    X = [list(r[:16]) for r in test]
    se, si = predict.score_rows(W2, X), scores(fin["winner"], test)
    le, li = [predict.label(s) for s in se], [label(s) for s in si]
    pa = app.predict(fin["winner"], test)
    parity = {"rows": len(test), "label_mismatches": sum(a != b for a, b in zip(le, li)),
              "label_mismatches_vs_app_predict": sum(a != b for a, b in zip(le, pa)),
              "max_abs_score_diff": max(abs(a - b) for ra, rb in zip(se, si) for a, b in zip(ra, rb))}
    tot = sel["fits"] + fin["fits"]
    rep = {"app": "stroke-budget-gate", "authored_by": "Claude Code", "dataset": DATASET,
           "data": {"train": len(train), "test": len(test),
                    "hashes": {"train": sel["train_hash"], "test": app.sha(app.canon(test))}},
           "selection": {k: sel[k] for k in ("frozen", "hash", "winner", "objective", "means", "trials", "curve")},
           "final": {"fits": fin["fits"], "rows": fin["rows"]},
           "fit_counts": {"selection": sel["fits"], "final": fin["fits"], "total": tot,
                          "note": "final=1 if baseline wins, else 2 (winner plus baseline refit on all train)"},
           "test": {"conditions": conds},
           "model": {"digest": model["integrity"]["digest"], "weights_hash": model["hashes"]["weights"],
                     "config_hash": model["hashes"]["config"]},
           "parity": parity, "seconds": round(time.perf_counter() - t0, 3), "caveats": CAVEATS}
    return {"report": rep, "model": model, "model_json": mj, "browser_check": {"rows": X, "labels": li}}


def compute(d=app.HERE):
    train, test = app.load_pool(d)
    return run(train, test)


_CSS = """*{box-sizing:border-box}body{margin:0;font:15px/1.4 system-ui,sans-serif;background:#f6f7f9;color:#1b1f24;overflow-x:hidden}
main{max-width:1100px;margin:0 auto;padding:8px;min-width:0}h1{font-size:1.4rem;margin:.2em 0}h2{font-size:1.1rem;margin:.8em 0 .3em}
p{overflow-wrap:anywhere;margin:.3em 0}.ctl{display:flex;flex-wrap:wrap;gap:8px;align-items:end;background:#fff;border:1px solid #d0d5dd;border-radius:8px;padding:8px;margin:4px 0}
label{display:flex;flex-direction:column;gap:2px;min-width:0;max-width:100%}select,button{font:inherit;max-width:100%;padding:5px 8px}
.tw{overflow-x:auto;max-width:100%}table{border-collapse:collapse;font-size:.8rem}th,td{border:1px solid #d0d5dd;padding:2px 5px;text-align:left;overflow-wrap:anywhere;background:#fff}
td.h{font-weight:700;background:#eef}td.d{background:#dfe}td.e{background:#fdd}#out.stale{opacity:.5}#status{font-weight:600}
.g{display:grid;grid-template-columns:repeat(auto-fill,minmax(min(100%,140px),1fr));gap:8px}
.g figure{margin:0;background:#fff;border:1px solid #d0d5dd;border-radius:6px;padding:4px;min-width:0}figcaption{font-size:.72rem;overflow-wrap:anywhere}svg{width:100%;height:auto;display:block}"""

_JS = """'use strict';
const $=id=>document.getElementById(id),NS='http://www.w3.org/2000/svg',NC=10;
let seq=0,D=null;
function el(t,x,c){const e=document.createElement(t);if(x!==undefined)e.textContent=String(x);if(c)e.className=c;return e}
function table(h,rows){const w=el('div',undefined,'tw'),t=el('table'),r0=el('tr');h.forEach(x=>r0.append(el('th',x)));t.append(r0);
rows.forEach(r=>{const tr=el('tr');r.forEach(c=>tr.append(c!==null&&typeof c==='object'?el('td',c.v,c.c):el('td',c)));t.append(tr)});w.append(t);return w}
const pct=x=>(100*x).toFixed(1)+'%',f4=x=>Number(x).toFixed(4);
function sec(o,t,kids){const s=el('section');s.append(el('h2',t),...kids);o.append(s)}
function ns(t,a){const e=document.createElementNS(NS,t);for(const k in a)e.setAttribute(k,String(a[k]));return e}
function draw(x){const s=ns('svg',{viewBox:'-8 -8 116 116',role:'img','aria-label':'Pen samples, true '+x.t+', predicted '+x.p});
const p=[];for(let k=0;k<8;k++)p.push([x.pts[2*k],100-x.pts[2*k+1]]);
s.append(ns('rect',{x:0,y:0,width:100,height:100,fill:'#fafafa',stroke:'#ccd'}));
s.append(ns('polyline',{points:p.map(q=>q.join(',')).join(' '),fill:'none',stroke:'#9ab','stroke-dasharray':'3 3'}));
p.forEach((q,k)=>{s.append(ns('circle',{cx:q[0],cy:q[1],r:3,fill:k?'#27a':'#c33'}));
const t=ns('text',{x:q[0]+3,y:q[1]-3,'font-size':8});t.textContent=String(k+1);s.append(t)});return s}
function fill(id,vals,labels){const s=$(id);s.replaceChildren();vals.forEach((v,i)=>{const o=el('option',labels?labels[i]:v);o.value=String(v);s.append(o)})}
function clear(){$('out').replaceChildren();$('conf').replaceChildren();$('errs').replaceChildren();$('ecount').textContent='';$('out').className='stale'}
function view(){if(!D)return;const c=D.report.test.conditions[+$('cond').value],m=c.confusion[$('cm').value];
$('conf').replaceChildren(table(['true/pred'].concat([0,1,2,3,4,5,6,7,8,9]),m.map((r,i)=>[{v:i,c:'h'}].concat(r.map((v,j)=>({v:v,c:i===j?'d':(v?'e':'')}))))));
const ft=$('ft').value,fp=$('fp').value,n=+$('fn').value;
const l=c.errors.filter(e=>(ft==='all'||e.t===+ft)&&(fp==='all'||e.p===+fp));
$('ecount').textContent='Winner errors in '+c.name+': '+c.n_errors+' total; '+l.length+' match filters; showing worst '+Math.min(n,l.length)+' by margin (predicted score minus true-class score).';
const g=el('div',undefined,'g');l.slice(0,n).forEach(e=>{const f=el('figure');
f.append(draw(e),el('figcaption','#'+e.i+' true '+e.t+' pred '+e.p+' margin '+f4(e.m)+' baseline '+e.b));g.append(f)});
$('errs').replaceChildren(g)}
function bcheck(){const W=D.model.weights,R=D.browser_check.rows,L=D.browser_check.labels;let bad=0;
for(let n=0;n<R.length;n++){const v=R[n].map(x=>x/100-0.5),f=v.concat(Array.from({length:14},(_,i)=>v[i+2]-v[i]),[1]);
let b=-1,bs=-Infinity;for(let c=0;c<NC;c++){let s=0;for(let i=0;i<31;i++)s+=f[i]*W[i][c];if(s>bs){bs=s;b=c}}
if(b!==L[n])bad++}return[R.length,bad]}
function render(){const r=D.report,s=r.selection,o=$('out'),fc=r.fit_counts,bc=bcheck(),pa=r.parity;o.replaceChildren();o.className='';
sec(o,'Frozen selection',[el('p','Winner: '+s.winner+'. Frozen before any test data was read. '+s.objective),
el('p','Fits: '+fc.selection+' selection ('+s.trials.length+' trials x 4 candidates) + '+fc.final+' final = '+fc.total+' total. Final refit rows: '+r.final.rows+'.'),
table(['Item','Value'],[['selection hash',s.hash],['train hash',r.data.hashes.train],['test hash',r.data.hashes.test],['model digest',r.model.digest]])]);
sec(o,'Validation objective by trial (selection only)',[table(['Candidate'].concat(s.trials.map(t=>'Trial '+t.trial),['Mean']),
s.means.map((m,i)=>[s.trials[0].candidates[i].name+(s.trials[0].candidates[i].name===s.winner?' (winner)':'')].concat(s.trials.map(t=>pct(t.candidates[i].objective)),[pct(m)])))]);
sec(o,'Prefix work, time and validation curve',[table(['Prefix','Fits','Rows','Seconds','Best','Mean objective'],
s.curve.map(c=>[c.prefix,c.fits,c.rows,c.seconds,c.best,pct(c.mean_objective)]))]);
sec(o,'Untouched test: baseline vs winner',[table(['Condition','Kind','Clip','Base acc','Base bal','Win acc','Win bal','Wins','Losses','Sign p'],
r.test.conditions.map(c=>[c.name,c.kind,pct(c.clip_frac),pct(c.baseline.acc),pct(c.baseline.bacc),pct(c.winner.acc),pct(c.winner.bacc),c.wins,c.losses,c.sign_p]))]);
sec(o,'Exported model parity',[el('p','Server: '+pa.rows+' test rows, '+pa.label_mismatches+' label mismatches, max abs score diff '+pa.max_abs_score_diff+' (independent predict.py logic vs in-process model).'),
el('p','Browser: recomputed labels from the downloadable model for '+bc[0]+' clean test rows, '+bc[1]+' mismatches.')]);
sec(o,'Caveats',r.caveats.map(x=>el('p',x)));
const cn=r.test.conditions.map(c=>c.name),cls=[0,1,2,3,4,5,6,7,8,9];
fill('cond',cn.map((_,i)=>i),cn);fill('cm',['winner','baseline']);fill('ft',['all'].concat(cls));fill('fp',['all'].concat(cls));fill('fn',[12,24,60]);view()}
function dl(name,text){const u=URL.createObjectURL(new Blob([text],{type:'application/json'})),a=el('a');
a.href=u;a.download=name;document.body.append(a);a.click();a.remove();setTimeout(()=>URL.revokeObjectURL(u),1000)}
async function load(){const my=++seq;D=null;$('export').disabled=true;$('model').disabled=true;clear();$('status').textContent='Running...';
try{const res=await fetch('/api/demo',{cache:'no-store'});const j=await res.json();if(my!==seq)return;if(!res.ok)throw new Error(j.error||('HTTP '+res.status));
D=j;render();$('export').disabled=false;$('model').disabled=false;$('status').textContent='Done: winner '+j.report.selection.winner+', '+j.report.fit_counts.total+' fits'}
catch(e){if(my===seq){D=null;$('export').disabled=true;$('model').disabled=true;clear();$('status').textContent='Error: '+e.message}}}
['cond','cm','ft','fp','fn'].forEach(i=>$(i).addEventListener('change',view));
$('reload').addEventListener('click',load);
$('export').addEventListener('click',()=>{if(D)dl('stroke-budget-gate-report.json',JSON.stringify(D.report,null,1))});
$('model').addEventListener('click',()=>{if(D)dl('stroke-budget-model.json',D.model_json)});
load();"""


def _h(s):
    return "'sha256-" + base64.b64encode(hashlib.sha256(s.encode()).digest()).decode() + "'"


CSP = (f"default-src 'none'; script-src {_h(_JS)}; style-src {_h(_CSS)}; connect-src 'self'; "
       "base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
PAGE = ("""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Stroke Budget Gate</title><style>""" + _CSS + """</style></head><body><main><h1>Stroke Budget Gate</h1>
<p>Three-trial augmentation selection on UCI Pendigits (Alpaydin &amp; Alimoglu, doi:10.24432/C5MG6K, CC BY 4.0). Authored by Claude Code. Test data is touched only after the selection is frozen and the final model is refit.</p>
<section class="ctl"><button id="reload" type="button">Reload</button><button id="export" type="button" disabled>Export JSON report</button><button id="model" type="button" disabled>Download model JSON</button></section>
<p id="status" role="status" aria-live="polite">Loading demo...</p><div id="out" class="stale"></div>
<section><h2>Confusion and worst errors (winner)</h2><div class="ctl">
<label>Condition<select id="cond"></select></label><label>Confusion model<select id="cm"></select></label>
<label>True class<select id="ft"></select></label><label>Predicted class<select id="fp"></select></label><label>Show<select id="fn"></select></label></div>
<div id="conf"></div><p id="ecount"></p><div id="errs" class="g"></div></section></main><script>""" + _JS + "</script></body></html>").encode()


def make_handler(body):
    class H(BaseHTTPRequestHandler):
        server_version, sys_version = "StrokeGate", ""

        def log_message(self, *a):
            pass

        def _send(self, code, data, ctype, extra=()):
            self.send_response(code)
            for k, v in (("Content-Type", ctype), ("Content-Length", str(len(data))), ("Cache-Control", "no-store"),
                         ("X-Content-Type-Options", "nosniff"), ("Referrer-Policy", "no-referrer"),
                         ("Content-Security-Policy", CSP), ("Connection", "close"), *extra):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _err(self, code, msg, extra=()):
            self._send(code, json.dumps({"error": msg}).encode(), "application/json", extra)

        def do_GET(self):
            port = self.server.server_address[1]
            if self.headers.get("Host", "") not in (f"127.0.0.1:{port}", f"localhost:{port}"):
                return self._err(403, "bad host")
            p = urlsplit(self.path).path
            if p == "/":
                return self._send(200, PAGE, "text/html; charset=utf-8")
            if p == "/api/demo":
                return self._send(200, body, "application/json")
            self._err(404, "not found")

        def _no(self):
            self._err(405, "read-only server", (("Allow", "GET"),))
        do_POST = do_PUT = do_DELETE = do_PATCH = _no
    return H


def make_server(body, port):
    return HTTPServer(("127.0.0.1", port), make_handler(body))


def bench(d=app.HERE):
    t0 = time.perf_counter()
    r = compute(d)["report"]
    c = next(x for x in r["test"]["conditions"] if x["name"] == "clean")
    return json.dumps({"bench": "stroke-budget-gate", "seconds": round(time.perf_counter() - t0, 3),
                       "trials": TRIALS, "fits": r["fit_counts"], "winner": r["selection"]["winner"],
                       "selection_hash": r["selection"]["hash"], "model_digest": r["model"]["digest"],
                       "clean_bacc_base_win": [c["baseline"]["bacc"], c["winner"]["bacc"]],
                       "parity": r["parity"]}, separators=(",", ":"))


def main(argv):
    try:
        if argv == ["--bench"]:
            print(bench())
            return 0
        if len(argv) == 1 and re.fullmatch(r"[0-9]{1,5}", argv[0]) and 1 <= int(argv[0]) <= 65535:
            body = json.dumps(compute(), separators=(",", ":")).encode()
            srv = make_server(body, int(argv[0]))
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
    print("usage: gate.py PORT | gate.py --bench", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
