#!/usr/bin/env python3
"""Standalone scorer for Stroke Budget models. Authored by Claude Code. Python 3.12 stdlib only.

Imports nothing from app.py or gate.py. Usage: python3 predict.py MODEL.json ROWS.csv
ROWS.csv: unlabeled, 16 integers 0..100 per line (x1,y1,...,x8,y8). Prints compact JSON.
Dataset: Alpaydin & Alimoglu, doi:10.24432/C5MG6K, CC BY 4.0. Read-only; no network.
"""
import hashlib
import json
import math
import re
import sys

FORMAT = "stroke-budget-model-v1"
NF, NC = 31, 10
MAX_MODEL, MAX_CSV, MAX_ROWS, WMAX = 1 << 20, 4 << 20, 50000, 1e4
CONTRACT = {"inputs": 16, "input_range": [0, 100], "input_order": "x1,y1,...,x8,y8", "features": NF, "classes": NC,
            "transform": "v=x/100-0.5 for 16 inputs; then v[i+2]-v[i] for i in 0..13; then bias 1.0",
            "score": "sumprod(features, W[:,c]); label=argmax, ties to lowest class"}
TOP = {"format", "authored_by", "dataset", "license", "feature_contract", "weights", "config", "hashes", "integrity"}
HEX = re.compile(r"[0-9a-f]{64}")


def canon(o):
    return json.dumps(o, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def sha(s):
    return hashlib.sha256(s.encode("ascii")).hexdigest()


def digest(doc):
    return sha(canon({k: v for k, v in doc.items() if k != "integrity"}))


def _pairs(pairs):
    d = {}
    for k, v in pairs:
        if k in d:
            raise ValueError(f"duplicate JSON key {k!r}")
        d[k] = v
    return d


def _const(c):
    raise ValueError(f"non-finite number {c}")


def parse_model(text):
    """Strictly validate; returns (weights as 31x10 floats, integrity digest)."""
    if len(text) > MAX_MODEL:
        raise ValueError("model file too large")
    try:
        doc = json.loads(text, object_pairs_hook=_pairs, parse_constant=_const)
    except json.JSONDecodeError as e:
        raise ValueError(f"model is not valid JSON: {e.msg}")
    except RecursionError:
        raise ValueError("model JSON nested too deeply")
    if not isinstance(doc, dict) or set(doc) != TOP:
        raise ValueError("schema: unexpected or missing top-level keys")
    if doc["format"] != FORMAT:
        raise ValueError("schema: unsupported format")
    if doc["feature_contract"] != CONTRACT:
        raise ValueError("schema: feature_contract differs from this predictor")
    if not all(isinstance(doc[k], str) for k in ("authored_by", "dataset", "license")):
        raise ValueError("schema: metadata must be strings")
    W = doc["weights"]
    if not (isinstance(W, list) and len(W) == NF and all(isinstance(r, list) and len(r) == NC for r in W)):
        raise ValueError(f"shape: weights must be {NF}x{NC}")
    for r in W:
        for v in r:
            if type(v) not in (int, float):
                raise ValueError("non-numeric weight")
            if type(v) is int:
                if abs(v) > WMAX:
                    raise ValueError(f"weight out of bounds (|w|>{WMAX:g})")
            elif not math.isfinite(v):
                raise ValueError("non-finite weight")
            elif abs(v) > WMAX:
                raise ValueError(f"weight out of bounds (|w|>{WMAX:g})")
    h, cfg = doc["hashes"], doc["config"]
    if not isinstance(cfg, dict) or not isinstance(h, dict) or set(h) != {"train", "config", "weights"} \
            or not all(isinstance(v, str) and HEX.fullmatch(v) for v in h.values()):
        raise ValueError("schema: bad hash field")
    try:
        hw, hc = sha(canon(W)), sha(canon(cfg))
    except (ValueError, RecursionError, OverflowError):
        raise ValueError("non-finite or invalid number in weights or config")
    if h["weights"] != hw or h["config"] != hc:
        raise ValueError("hash mismatch: weights or config do not match recorded hash")
    ig = doc["integrity"]
    if not isinstance(ig, dict) or set(ig) != {"alg", "digest"} or ig["alg"] != "sha256" or ig["digest"] != digest(doc):
        raise ValueError("integrity digest mismatch")
    return [[float(v) for v in r] for r in W], ig["digest"]


def parse_rows(text):
    if len(text) > MAX_CSV:
        raise ValueError("csv too large")
    lines = text.replace("\r\n", "\n").split("\n")
    if lines and lines[-1] == "":
        lines.pop()
    if not lines:
        raise ValueError("csv has no rows")
    if len(lines) > MAX_ROWS:
        raise ValueError(f"csv has more than {MAX_ROWS} rows")
    rows = []
    for n, line in enumerate(lines, 1):
        parts = line.split(",")
        if len(parts) != 16:
            raise ValueError(f"line {n}: expected exactly 16 comma-separated integers (unlabeled)")
        if not all(re.fullmatch(r"0|[1-9][0-9]{0,2}", p) for p in parts):
            raise ValueError(f"line {n}: fields must be plain non-negative integers")
        v = [int(p) for p in parts]
        if max(v) > 100:
            raise ValueError(f"line {n}: coordinate out of bounds 0..100")
        rows.append(v)
    return rows


def feat(r):
    v = [x / 100 - 0.5 for x in r]
    return v + [v[i + 2] - v[i] for i in range(14)] + [1.0]


def score_rows(W, rows):
    cols = [[W[i][c] for i in range(NF)] for c in range(NC)]
    return [[math.sumprod(feat(r), col) for col in cols] for r in rows]


def label(s):
    return max(range(NC), key=s.__getitem__)


def _read(path, limit):
    with open(path, "rb") as f:
        b = f.read(limit + 1)
    if len(b) > limit:
        raise ValueError(f"{path}: file too large")
    try:
        return b.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError(f"{path}: not valid UTF-8")


def main(argv):
    if len(argv) != 2:
        print("usage: predict.py MODEL.json ROWS.csv", file=sys.stderr)
        return 2
    try:
        W, dg = parse_model(_read(argv[0], MAX_MODEL))
        rows = parse_rows(_read(argv[1], MAX_CSV))
    except (ValueError, OSError) as e:
        print(f"error: {e}", file=sys.stderr)
        return 1
    out = []
    for i, s in enumerate(score_rows(W, rows), 1):
        top = sorted(s, reverse=True)
        out.append({"row": i, "label": label(s), "margin": round(top[0] - top[1], 6)})
    print(json.dumps({"model_digest": dg, "rows": len(rows), "predictions": out}, separators=(",", ":")))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
