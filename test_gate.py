#!/usr/bin/env python3
"""Tests for gate.py and predict.py. Authored by Claude Code. Run: python3 -m unittest -v test_gate"""
import ast
import contextlib
import http.client
import inspect
import io
import json
import os
import tempfile
import threading
import unittest
from unittest import mock

import app
import gate
import predict

FITS, P, TRAIN, TEST = [], None, None, None


def strip(o):
    if isinstance(o, dict):
        return {k: strip(v) for k, v in o.items() if k not in ("seconds", "cum_seconds")}
    return [strip(v) for v in o] if isinstance(o, list) else o


def setUpModule():
    global P, TRAIN, TEST
    TRAIN, TEST = app.load_pool()
    real = app.fit

    def spy(rows):
        FITS.append(len(rows))
        return real(rows)
    with mock.patch.object(app, "fit", spy):
        P = gate.run(TRAIN, TEST)


def good():
    return json.loads(json.dumps(P["model"]))


def refresh(d):
    d["hashes"]["weights"] = predict.sha(predict.canon(d["weights"]))
    d["hashes"]["config"] = predict.sha(predict.canon(d["config"]))
    d["integrity"]["digest"] = predict.digest(d)
    return d


class Design(unittest.TestCase):
    def test_actual_fit_calls(self):
        R = P["report"]
        self.assertEqual(R["fit_counts"]["selection"], 12)
        self.assertIn(R["fit_counts"]["final"], (1, 2))
        self.assertEqual(R["fit_counts"]["final"], 1 if R["selection"]["winner"] == "baseline" else 2)
        self.assertEqual(len(FITS), R["fit_counts"]["total"])
        self.assertEqual(FITS[:12], [600, 1200, 1200, 1200] * 3)
        self.assertEqual(FITS[12], 800 if R["selection"]["winner"] == "baseline" else 1600)
        if len(FITS) == 14:
            self.assertEqual(FITS[13], 800)

    def test_splits_stratified_and_seeds_disjoint(self):
        vals = []
        for s in gate.SPLIT_SEEDS:
            fr, va = gate.split(TRAIN, s)
            self.assertEqual((len(fr), len(va)), (600, 200))
            self.assertTrue(all(sum(r[16] == c for r in va) == 20 for c in range(10)))
            self.assertEqual(len({r[:16] for r in fr} & {r[:16] for r in va}), 0)
            vals.append({r[:16] for r in va})
        self.assertNotEqual(vals[0], vals[1])
        self.assertNotEqual(vals[1], vals[2])
        plan = gate.seed_plan()
        self.assertEqual(len(plan), len(set(map(str, plan))))

    def test_no_test_peeks_before_freeze(self):
        self.assertEqual(list(inspect.signature(gate.select).parameters), ["train"])
        keys, seen = {r[:16] for r in TEST}, []
        rp, rf = app.predict, app.fit
        with mock.patch.object(app, "predict", lambda W, rows: seen.extend(r[:16] for r in rows) or rp(W, rows)), \
                mock.patch.object(app, "fit", lambda rows: seen.extend(r[:16] for r in rows) or rf(rows)):
            sel = gate.select(TRAIN)
        self.assertTrue(sel["frozen"])
        self.assertTrue(seen)
        self.assertFalse(keys & set(seen))

    def test_selection_arithmetic_and_tie(self):
        S = P["report"]["selection"]
        for i, m in enumerate(S["means"]):
            vals = [t["candidates"][i]["objective"] for t in S["trials"]]
            self.assertAlmostEqual(m, sum(vals) / 3, places=12)
        for t in S["trials"]:
            for c in t["candidates"]:
                self.assertAlmostEqual(c["objective"], (c["clean"] + c["perturbed"]) / 2, places=12)
        self.assertEqual(S["winner"], app.CANDS[S["means"].index(max(S["means"]))][0])
        self.assertEqual([c["fits"] for c in S["curve"]], [3, 6, 9, 12])
        self.assertEqual(gate.pick([0.5, 0.5, 0.5, 0.5]), 0)
        self.assertEqual(gate.pick([0.4, 0.5, 0.5, 0.3]), 1)

    def test_leakage_by_relabeling_test(self):
        t2 = [r[:16] + ((r[16] + 1) % 10,) for r in TEST]
        Q = gate.run(TRAIN, t2)
        self.assertEqual(Q["report"]["selection"]["hash"], P["report"]["selection"]["hash"])
        self.assertEqual(Q["model"], P["model"])
        self.assertEqual(Q["report"]["model"], P["report"]["model"])
        a, b = P["report"]["test"]["conditions"][0], Q["report"]["test"]["conditions"][0]
        self.assertNotEqual(a["winner"]["acc"], b["winner"]["acc"])
        self.assertEqual(Q["report"]["parity"]["label_mismatches"], 0)

    def test_replay_identical(self):
        Q = gate.run(TRAIN, TEST)
        self.assertEqual(json.dumps(Q["model"]), json.dumps(P["model"]))
        self.assertEqual(strip(Q["report"]), strip(P["report"]))
        self.assertEqual(Q["browser_check"], P["browser_check"])


class Results(unittest.TestCase):
    def test_confusion_and_errors(self):
        for c in P["report"]["test"]["conditions"]:
            for m, key in (("winner", "winner"), ("baseline", "baseline")):
                cm = c["confusion"][m]
                self.assertEqual(sum(map(sum, cm)), 400)
                self.assertAlmostEqual(sum(cm[i][i] for i in range(10)) / 400, c[key]["acc"], places=4)
            cm = c["confusion"]["winner"]
            self.assertEqual(c["n_errors"], 400 - sum(cm[i][i] for i in range(10)))
            self.assertEqual(len(c["errors"]), c["n_errors"])
            ms = [e["m"] for e in c["errors"]]
            self.assertEqual(ms, sorted(ms, reverse=True))
            self.assertTrue(all(m >= 0 for m in ms))
            self.assertTrue(all(e["t"] != e["p"] and len(e["pts"]) == 16 for e in c["errors"]))

    def test_clean_metrics_match_app_on_exported_weights(self):
        W = P["model"]["weights"]
        y = [r[16] for r in TEST]
        self.assertEqual(app.r4(app.metrics(y, app.predict(W, TEST))["acc"]),
                         P["report"]["test"]["conditions"][0]["winner"]["acc"])
        n, s, kw = app.STRESS[0]
        c = P["report"]["test"]["conditions"][2]
        self.assertEqual(c["name"], n)
        _, cf = app.perturb(TEST, seed=s, **kw)
        self.assertEqual(app.r4(cf), c["clip_frac"])

    def test_parity_all_400(self):
        pa = P["report"]["parity"]
        self.assertEqual((pa["rows"], pa["label_mismatches"], pa["label_mismatches_vs_app_predict"]), (400, 0, 0))
        self.assertLess(pa["max_abs_score_diff"], 1e-12)
        W, _ = predict.parse_model(json.dumps(P["model"]))
        s = predict.score_rows(W, [list(r[:16]) for r in TEST])
        self.assertEqual([predict.label(x) for x in s], P["browser_check"]["labels"])

    def test_model_metadata(self):
        m = P["model"]
        self.assertEqual(m["integrity"]["digest"], predict.digest(m))
        self.assertEqual(m["license"], "CC BY 4.0")
        self.assertIn("10.24432/C5MG6K", m["dataset"])
        self.assertEqual(m["hashes"]["train"], app.sha(app.canon(TRAIN)))
        self.assertNotIn("test", m["hashes"])


class PredictCLI(unittest.TestCase):
    def run_cli(self, model_text, csv_text):
        with tempfile.TemporaryDirectory() as d:
            mp, cp = os.path.join(d, "m.json"), os.path.join(d, "r.csv")
            for p, t in ((mp, model_text), (cp, csv_text)):
                with open(p, "wb") as f:
                    f.write(t if isinstance(t, bytes) else t.encode())
            o, e = io.StringIO(), io.StringIO()
            with contextlib.redirect_stdout(o), contextlib.redirect_stderr(e):
                code = predict.main([mp, cp])
        return code, o.getvalue(), e.getvalue()

    def test_cli_matches_on_400_rows(self):
        csv = "\n".join(",".join(map(str, r[:16])) for r in TEST) + "\n"
        code, out, _ = self.run_cli(json.dumps(P["model"]), csv)
        self.assertEqual(code, 0)
        j = json.loads(out)
        self.assertEqual([p["label"] for p in j["predictions"]], P["browser_check"]["labels"])
        self.assertEqual(j["rows"], 400)
        self.assertEqual(j["model_digest"], P["model"]["integrity"]["digest"])

    def test_cli_errors(self):
        m = json.dumps(P["model"])
        self.assertEqual(self.run_cli(m, "1,2\n")[0], 1)
        self.assertEqual(self.run_cli(m, b"\xff\xfe")[0], 1)
        self.assertEqual(self.run_cli(b"\xff", "0," * 15 + "0\n")[0], 1)
        with contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(predict.main(["only-one"]), 2)
            self.assertEqual(predict.main(["/nonexistent/m", "/nonexistent/c"]), 1)


class Malformed(unittest.TestCase):
    def bad(self, text, rx):
        with self.assertRaisesRegex(ValueError, rx):
            predict.parse_model(text if isinstance(text, str) else json.dumps(text))

    def test_models(self):
        t = json.dumps(good())
        self.bad('{"format":"a",' + t[1:], "duplicate")
        d = good(); d["weights"][0][0] = 0.123456789
        s = json.dumps(d)
        self.assertEqual(s.count("0.123456789"), 1)
        for tok in ("NaN", "Infinity", "-Infinity", "1e999", "-1e999"):
            txt = s.replace("0.123456789", tok)
            self.assertIn("[[" + tok + ",", txt)
            self.assertNotIn("0.123456789", txt)
            self.bad(txt, "non-finite")
        d = good(); d["weights"][0][0] = 1e5; self.bad(refresh(d), "bounds")
        d = good(); d["weights"][0][0] = True; self.bad(refresh(d), "non-numeric")
        d = good(); d["weights"][1][1] = "0.5"; self.bad(refresh(d), "non-numeric")
        d = good(); d["weights"].pop(); self.bad(refresh(d), "shape")
        d = good(); d["weights"][3].pop(); self.bad(refresh(d), "shape")
        d = good(); d["extra"] = 1; self.bad(refresh(d), "schema")
        d = good(); del d["config"]; self.bad(d, "schema")
        d = good(); d["feature_contract"]["inputs"] = 15; self.bad(refresh(d), "feature_contract")
        d = good(); d["format"] = "v2"; self.bad(refresh(d), "format")
        d = good(); d["hashes"]["train"] = "zz"; self.bad(refresh(d), "hash field")
        d = good(); d["weights"][0][0] += 0.5; self.bad(d, "hash mismatch")
        d = good(); d["config"]["winner"] = "x"; self.bad(d, "hash mismatch")
        d = good(); d["license"] = "MIT"; self.bad(d, "integrity")
        d = good(); d["integrity"]["digest"] = "0" * 64; self.bad(d, "integrity")
        d = good(); d["integrity"]["alg"] = "md5"; self.bad(d, "integrity")
        self.bad("[]", "schema")
        self.bad("{", "not valid JSON")
        self.bad("0" * (predict.MAX_MODEL + 1), "too large")
        self.bad("[" * 200000, "nested|not valid")

    def test_integral_float_config_needs_exact_text(self):
        def js(o):   # emulates JS JSON.stringify number formatting: 12.0 -> 12
            if isinstance(o, dict):
                return {k: js(v) for k, v in o.items()}
            if isinstance(o, list):
                return [js(v) for v in o]
            return int(o) if isinstance(o, float) and o.is_integer() else o
        d = good(); d["config"]["val_noise"]["deg"] = 12.0; refresh(d)
        text = json.dumps(d, indent=1)
        self.assertIn("12.0", text)
        _, dg = predict.parse_model(text)
        self.assertEqual(dg, d["integrity"]["digest"])
        self.bad(json.dumps(js(d)), "hash mismatch")

    def test_huge_int_and_nested_nonfinite(self):
        d = good(); d["weights"][0][0] = 10 ** 400; self.bad(refresh(d), "bounds")
        d = good(); d["weights"][0][0] = -10 ** 400; self.bad(refresh(d), "bounds")
        d = good(); d["config"]["bad"] = [{"y": 0.987654321}]
        s = json.dumps(d)
        self.assertEqual(s.count("0.987654321"), 1)
        for tok in ("NaN", "-Infinity", "1e999", "-1e999"):
            self.bad(s.replace("0.987654321", tok), "non-finite")

    def test_csv(self):
        ok = ",".join(["50"] * 16)
        self.assertEqual(len(predict.parse_rows(ok + "\n" + ok + "\n")), 2)
        self.assertEqual(len(predict.parse_rows(ok + "\r\n")), 1)
        for text, rx in (("", "no rows"), (",".join(["1"] * 15), "16"), (",".join(["1"] * 17), "16"),
                         (",".join(["101"] + ["1"] * 15), "bounds"), (",".join(["-1"] + ["1"] * 15), "integers"),
                         (",".join(["1.5"] + ["1"] * 15), "integers"), (",".join(["0x1"] + ["1"] * 15), "integers"),
                         (",".join(["07"] + ["1"] * 15), "integers"), (",".join(["\u0663"] + ["1"] * 15), "integers"),
                         (",".join(["NaN"] + ["1"] * 15), "integers"), (" " + ok, "integers"),
                         ("a," * 15 + "b", "integers"), (ok + "\n\n" + ok, "integers"),
                         ("\n".join([ok] * (predict.MAX_ROWS + 1)), "more than")):
            with self.assertRaisesRegex(ValueError, rx):
                predict.parse_rows(text)


class Server(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.body = json.dumps(P, separators=(",", ":")).encode()
        cls.srv = gate.make_server(cls.body, 0)
        cls.port = cls.srv.server_address[1]
        cls.th = threading.Thread(target=cls.srv.serve_forever, daemon=True)
        cls.th.start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def req(self, method, path, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        c.request(method, path, headers=headers or {})
        r = c.getresponse()
        return r.status, dict(r.getheaders()), r.read()

    def test_routes(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")
        s, h, b = self.req("GET", "/api/demo")
        self.assertEqual(s, 200)
        j = json.loads(b)
        self.assertEqual(set(j), {"report", "model", "model_json", "browser_check"})
        self.assertEqual(j["report"]["fit_counts"]["total"], P["report"]["fit_counts"]["total"])
        s, h, b = self.req("GET", "/")
        self.assertEqual(s, 200)
        self.assertIn("default-src 'none'", h["Content-Security-Policy"])
        self.assertIn("connect-src 'self'", h["Content-Security-Policy"])
        self.assertEqual(self.req("GET", "/api/demo", {"Host": "evil.example"})[0], 403)
        self.assertEqual(self.req("GET", "/nope")[0], 404)
        for m in ("POST", "PUT", "DELETE", "PATCH"):
            self.assertEqual(self.req(m, "/api/demo")[0], 405)

    def test_download_payload_is_exact_server_text(self):
        j = json.loads(self.req("GET", "/api/demo")[2])
        mj = j["model_json"]
        self.assertIsInstance(mj, str)
        self.assertEqual(mj, P["model_json"])
        self.assertEqual(json.loads(mj), j["model"])
        self.assertEqual(predict.canon(json.loads(mj)["config"]), predict.canon(P["model"]["config"]))
        csv = "\n".join(",".join(map(str, r[:16])) for r in TEST[:20]) + "\n"
        code, out, err = PredictCLI.run_cli(None, mj, csv)   # run_cli does not use self
        self.assertEqual((code, err), (0, ""))
        res = json.loads(out)
        self.assertEqual(res["model_digest"], P["model"]["integrity"]["digest"])
        self.assertEqual([p["label"] for p in res["predictions"]], P["browser_check"]["labels"][:20])

    def test_page_static_safety(self):
        page, js = gate.PAGE.decode(), gate._JS
        for bad in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval(", "new Function", "XMLHttpRequest"):
            self.assertNotIn(bad, js)
        self.assertNotIn("src=", page.replace("<script>", ""))
        allowed = "a.href=u;"
        self.assertEqual(js.count(allowed), 1)
        self.assertEqual(js.count(".href"), 1)
        self.assertIn("const u=URL.createObjectURL(new Blob([text],{type:'application/json'})),a=el('a');\n" + allowed, js)
        self.assertIn("dl('stroke-budget-model.json',D.model_json)", js)
        self.assertNotIn("JSON.stringify(D.model", js)
        self.assertEqual(js.count("JSON.stringify"), 1)
        self.assertNotIn("href=", page.replace(allowed, ""))
        self.assertNotIn("https://", page)
        self.assertIn("meta name=\"viewport\"", page)
        self.assertIn("min(100%,140px)", page)
        self.assertGreaterEqual(js.count("$('export').disabled=true"), 2)
        self.assertGreaterEqual(js.count("$('model').disabled=true"), 2)
        for i in ('id="export"', 'id="model"', 'id="ft"', 'id="fp"'):
            self.assertIn(i, page)
        self.assertEqual(js.count("fetch("), 1)
        self.assertIn("/api/demo", js)


class Sources(unittest.TestCase):
    def imports(self, path):
        names = set()
        with open(path, encoding="utf-8") as f:
            tree = ast.parse(f.read())
        for n in ast.walk(tree):
            if isinstance(n, ast.Import):
                names |= {a.name for a in n.names}
            elif isinstance(n, ast.ImportFrom):
                names.add(n.module)
        return names

    def test_imports_and_independence(self):
        self.assertEqual(self.imports("predict.py"), {"hashlib", "json", "math", "re", "sys"})
        g = self.imports("gate.py")
        self.assertTrue(g.isdisjoint({"subprocess", "socket", "urllib.request", "os", "http.client", "ctypes"}))
        self.assertLessEqual(g, {"base64", "hashlib", "json", "random", "re", "sys", "time", "http.server",
                                 "urllib.parse", "app", "predict"})

    def test_no_writes(self):
        for path in ("gate.py", "predict.py"):
            with open(path, encoding="utf-8") as f:
                tree = ast.parse(f.read())
            for n in ast.walk(tree):
                if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "open":
                    self.assertEqual(path, "predict.py")
                    self.assertEqual([a.value for a in n.args[1:]], ["rb"])


if __name__ == "__main__":
    unittest.main()
