"""Tests for app.py. Run: python3 -m unittest -v   (Authored by Claude Code)

Synthetic pendigits-format files are generated in a temp directory so the logic
is testable without the real data; real-data tests run only if the files exist.
"""
import http.client
import json
import math
import os
import random
import tempfile
import threading
import unittest
from unittest import mock

import app


def proto(c, rng):
    pts = []
    for t in range(8):
        a = 2 * math.pi * t / 8
        x = 50 + 38 * math.cos(a * (1 + c % 3) + c)
        y = 50 + 38 * math.sin(a * (1 + c // 3) + 0.5 * c)
        pts += [x + rng.uniform(-3, 3), y + rng.uniform(-3, 3)]
    return [min(100, max(0, round(v))) for v in pts]


def gen(per, rng):
    return [tuple(proto(c, rng)) + (c,) for c in range(10) for _ in range(per)]


def write(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(" " + ", ".join(map(str, r)) + "\n")


TMP = ENG = None


def setUpModule():
    global TMP, ENG
    TMP = tempfile.TemporaryDirectory()
    rng = random.Random(7)
    tra, tes = gen(95, rng), gen(55, rng)
    tra[5:5] = [tra[0], tra[1]]            # exact duplicates must be skipped
    tes.insert(3, tra[10])                 # train/test duplicate must be skipped
    write(os.path.join(TMP.name, "pendigits.tra"), tra)
    write(os.path.join(TMP.name, "pendigits.tes"), tes)
    ENG = app.Engine(TMP.name)


def tearDownModule():
    TMP.cleanup()


class DataTests(unittest.TestCase):
    def test_parse(self):
        self.assertEqual(app.parse_csv(" 1, 2,3,4,5,6,7,8,9,10,11,12,13,14,15,16 ,3\n\n")[0][16], 3)
        bad = ["1,2,3", ",".join(["1"] * 16 + ["10"]), ",".join(["101"] + ["1"] * 16),
               ",".join(["a"] + ["1"] * 16), ",".join(["-1"] + ["1"] * 16), ""]
        for b in bad:
            with self.assertRaises(ValueError):
                app.parse_csv(b)

    def test_pool_counts_order_dupes(self):
        tr, te = ENG.train, ENG.test
        self.assertEqual((len(tr), len(te)), (800, 400))
        for c in range(10):
            self.assertEqual(sum(r[16] == c for r in tr), 80)
            self.assertEqual(sum(r[16] == c for r in te), 40)
        ktr, kte = [r[:16] for r in tr], [r[:16] for r in te]
        self.assertEqual(len(set(ktr)), 800)
        self.assertFalse(set(ktr) & set(kte))
        self.assertEqual(len(set(kte)), 400)

    def test_split_stratified_disjoint_deterministic(self):
        f, v = app.split(ENG.train)
        self.assertEqual((len(f), len(v)), (600, 200))
        self.assertEqual(sorted(sum(r[16] == c for r in v) for c in range(10)), [20] * 10)
        self.assertFalse({r[:16] for r in f} & {r[:16] for r in v})
        self.assertEqual(app.split(ENG.train), (f, v))

    def test_no_leakage_across_sets(self):
        res = ENG.run(2)
        f, v = app.split(ENG.train)
        te = {r[:16] for r in ENG.test}
        self.assertFalse(te & ({r[:16] for r in f} | {r[:16] for r in v}))
        self.assertEqual(res["data"]["fit"] + res["data"]["val"], 800)

    def test_holdout_validation(self):
        rng = random.Random(99)
        good = [r for r in gen(3, rng) if r[:16] not in ENG.train_keys]
        self.assertEqual(len(app.validate_holdout(app.canon(good), ENG.train_keys)), len(good))
        cases = {"missing class": [r for r in good if r[16] != 4], "dup": good + [good[0]],
                 "overlap": good + [ENG.train[0]], "too many": gen(81, random.Random(5))}
        for name, rows in cases.items():
            with self.assertRaises(ValueError, msg=name):
                app.validate_holdout(app.canon(rows), ENG.train_keys)
        with self.assertRaises(ValueError):
            app.validate_holdout("1,2,3\n", ENG.train_keys)


class ModelTests(unittest.TestCase):
    def test_solve(self):
        W = app.solve([[2.0, 0.0], [0.0, 4.0]], [[2.0], [8.0]])
        self.assertEqual(W, [[1.0], [2.0]])

    def test_classifier_beats_chance(self):
        sel = ENG.select(1)
        self.assertGreater(sel["view"]["baseline"]["clean"], 0.8)

    def test_metrics_and_tiebreak(self):
        m = app.metrics([0, 0, 1, 1, 1, 1], [0, 1, 1, 1, 1, 1])
        self.assertAlmostEqual(m["acc"], 5 / 6)
        self.assertAlmostEqual(m["bacc"], (0.5 + 1.0) / 2)
        self.assertEqual(app.argbest([0.5, 0.9, 0.9, 0.1]), 1)
        self.assertEqual(app.sign_p(0, 0), 1.0)
        self.assertAlmostEqual(app.sign_p(0, 5), 2 / 32)

    def test_perturb_deterministic_clip_seeds(self):
        rows = ENG.test[:20]
        a = app.perturb(rows, 5, deg=10, sigma=2)
        self.assertEqual(a, app.perturb(rows, 5, deg=10, sigma=2))
        self.assertNotEqual(a[0], app.perturb(rows, 6, deg=10, sigma=2)[0])
        self.assertGreater(app.perturb(rows, 1, dx=40.0)[1], 0)
        self.assertEqual(app.perturb(rows, 1)[1], 0)
        seeds = [app.VAL["seed"], app.TEST["seed"]] + [s for _, s, _ in app.STRESS]
        self.assertEqual(len(set(seeds)), len(seeds))

    def test_determinism(self):
        e2 = app.Engine(TMP.name)
        self.assertEqual(json.dumps(ENG.run(3), sort_keys=True), json.dumps(e2.run(3), sort_keys=True))

    def test_budget_and_work(self):
        for b in (1, 2, 3, 4):
            v = ENG.select(b)["view"]
            self.assertEqual([c["name"] for c in v["candidates"]], [c[0] for c in app.CANDS[:b]])
            self.assertEqual(v["candidates"][0]["name"], "baseline")
            self.assertEqual(v["work"]["fits"], b)
            self.assertEqual(v["work"]["rows"], sum(c["rows"] for c in v["candidates"]))
            self.assertIn(v["winner"], [c["name"] for c in v["candidates"]])
        for bad in (0, 5, "4"):
            with self.assertRaises(ValueError):
                ENG.select(bad)

    def test_fit_call_count_fresh_engine(self):
        real = app.fit
        for b in (1, 2, 3, 4):
            e = app.Engine(TMP.name)
            calls = []

            def counted(rows, _c=calls):
                _c.append(len(rows))
                return real(rows)
            with mock.patch.object(app, "fit", counted):
                v = e.select(b)["view"]
            self.assertEqual(len(calls), b)            # budget is the TOTAL, baseline included
            self.assertEqual(v["work"]["fits"], b)
            self.assertEqual(sum(calls), v["work"]["rows"])
            self.assertEqual(calls[0], 600)            # baseline trained first, on fit rows only
            self.assertEqual([c["name"] for c in v["candidates"]].count("baseline"), 1)
            with mock.patch.object(app, "fit", counted):
                e.select(b)                            # cached: no further fits
            self.assertEqual(len(calls), b)
        self.assertEqual([c[0] for c in app.CANDS], ["baseline", "rotation", "jitter", "combined"])

    def test_baseline_eligible_and_wins_ties(self):
        for b in (1, 2, 3, 4):
            v = ENG.select(b)["view"]
            objs = [c["objective"] for c in v["candidates"]]
            win = [c["name"] for c in v["candidates"]].index(v["winner"])
            self.assertGreaterEqual(objs[win], max(objs) - 1e-4)
            if all(objs[0] > o for o in objs[1:]):
                self.assertEqual(v["winner"], "baseline")
            self.assertEqual(v["baseline"]["objective"], objs[0])
        self.assertEqual(ENG.select(1)["view"]["winner"], "baseline")
        self.assertEqual(len(ENG.select(1)["view"]["candidates"]), 1)
        # exact tie: an identical no-op candidate must lose to the baseline
        tie = (("baseline", 0, 0.0, 0.0), ("noop", 0, 0.0, 0.0))
        with mock.patch.object(app, "CANDS", tie):
            v = app.Engine(TMP.name).select(2)["view"]
        c = v["candidates"]
        self.assertEqual(c[0]["objective"], c[1]["objective"])
        self.assertEqual(v["winner"], "baseline")

    def test_holdout_cannot_change_selection(self):
        r1 = ENG.run(3)
        e2 = app.Engine(TMP.name)
        e2.test = [r[:16] + ((r[16] + 1) % 10,) for r in e2.test]   # corrupt the test labels first
        r2 = e2.run(3)
        self.assertEqual(r1["selection"], r2["selection"])
        self.assertEqual(r1["data"]["hashes"]["fit"], r2["data"]["hashes"]["fit"])
        self.assertNotEqual(r1["data"]["hashes"]["test"], r2["data"]["hashes"]["test"])
        self.assertNotEqual(r1["test"], r2["test"])
        up = app.canon([r for r in gen(3, random.Random(3)) if r[:16] not in ENG.train_keys])
        self.assertEqual(ENG.run(3, up)["selection"], r1["selection"])

    def test_result_shape(self):
        r = ENG.run(4)
        names = [c["name"] for c in r["test"]["conditions"]]
        self.assertEqual(names, ["clean", "perturbed"] + [s[0] for s in app.STRESS])
        for c in r["test"]["conditions"]:
            self.assertLessEqual(c["wins"] + c["losses"], r["data"]["test"])
        for c in r["test"]["classes"]:
            self.assertLessEqual(len(c["examples"]), 2)
            for x in c["examples"]:
                self.assertEqual(len(x["pts"]), 16)
                self.assertNotEqual(x["winner"], x["true"])

    def test_bench_compact(self):
        s = app.bench(ENG, 2)
        self.assertNotIn(", ", s)
        self.assertEqual(json.loads(s)["budget"], 2)


class HttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.srv = app.make_server(ENG, 0)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.srv.server_close()

    def req(self, method, path, body=None, headers=None):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=30)
        c.request(method, path, body=body, headers=headers or {})
        r = c.getresponse()
        data = r.read()
        c.close()
        return r.status, dict(r.getheaders()), data

    def test_bound_loopback(self):
        self.assertEqual(self.srv.server_address[0], "127.0.0.1")

    def test_page(self):
        st, h, b = self.req("GET", "/")
        self.assertEqual(st, 200)
        t = b.decode()
        for i in ('id="file"', 'id="export"', 'id="status"', 'width=device-width'):
            self.assertIn(i, t)
        self.assertIn("disabled", t)
        self.assertNotIn("innerHTML", t)
        self.assertIn("script-src 'sha256-", h["Content-Security-Policy"])
        self.assertEqual(h["X-Content-Type-Options"], "nosniff")

    def test_demo_and_budget(self):
        st, _, b = self.req("GET", "/api/demo")
        self.assertEqual((st, json.loads(b)["budget"]), (200, 4))
        self.assertEqual(json.loads(self.req("GET", "/api/demo?budget=2")[2])["budget"], 2)
        for q in ("budget=0", "budget=5", "budget=x", "budget=1&budget=2", "other=1"):
            self.assertEqual(self.req("GET", "/api/demo?" + q)[0], 400, q)
        self.assertEqual(self.req("GET", "/nope")[0], 404)

    def test_post(self):
        hdr = {"Content-Type": "text/plain"}
        up = app.canon([r for r in gen(3, random.Random(11)) if r[:16] not in ENG.train_keys])
        st, _, b = self.req("POST", "/api/evaluate?budget=2", up, hdr)
        j = json.loads(b)
        self.assertEqual((st, j["data"]["test_source"], j["data"]["test"]), (200, "upload", 30))
        st, _, b = self.req("POST", "/api/evaluate", "", hdr)
        self.assertEqual(json.loads(b)["data"]["test_source"], "bundled")
        self.assertEqual(self.req("POST", "/api/evaluate", "1,2,3\n", hdr)[0], 400)
        self.assertEqual(self.req("POST", "/api/evaluate", up, {"Content-Type": "application/json"})[0], 415)
        self.assertEqual(self.req("POST", "/api/evaluate", b"x" * (app.MAX_BYTES + 1), hdr)[0], 413)
        self.assertEqual(self.req("POST", "/api/evaluate", b"\xff\xfe", hdr)[0], 400)

    def test_bad_host(self):
        self.assertEqual(self.req("GET", "/api/demo", headers={"Host": "evil.example"})[0], 403)


@unittest.skipUnless(all(os.path.exists(os.path.join(app.HERE, n)) for n in ("pendigits.tra", "pendigits.tes")),
                     "real pendigits files not present")
class RealDataTests(unittest.TestCase):
    def test_real_demo_fast_and_sized(self):
        import time
        t = time.perf_counter()
        e = app.Engine()
        r = e.run(4)
        self.assertLess(time.perf_counter() - t, 4.0)
        self.assertEqual((r["data"]["fit"], r["data"]["val"], r["data"]["test"]), (600, 200, 400))


if __name__ == "__main__":
    unittest.main()
