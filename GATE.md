# Stroke Budget Gate

Companion to `app.py` (left unchanged). Authored by Claude Code. Python 3.12, standard library only.
Files: `gate.py` (dashboard, selection, bench), `predict.py` (standalone scorer), `test_gate.py`, `GATE.md`.

## Usage

    python3 gate.py PORT                       # serves http://127.0.0.1:PORT/ ; loads GET /api/demo on page load
    python3 gate.py --bench                    # one compact JSON line
    python3 predict.py MODEL.json ROWS.csv     # score unlabeled rows
    python3 -m unittest -v test_gate

Run from the directory containing `app.py`, `pendigits.tra` and `pendigits.tes`. The server computes everything at startup (13-14 fits) and then only serves the cached JSON. It is read-only (GET only), checks the Host header, sends a hash-pinned CSP, never writes files and makes no outbound requests. The only subprocess-free, network-free code paths are `app.load_pool` reads.

## Protocol

1. **Selection (train only).** Three predeclared stratified train/validation splits of the 800-row bundled train pool (600 fit / 200 validation, 20 per class). Each trial has its own split seed, validation-noise seed and augmentation seeds; all seeds are distinct from each other and from the test and stress seeds (`gate.seed_plan()`, tested).
2. **Candidates.** Fixed order from `app.CANDS`: baseline, rotation, jitter, combined. Each candidate is fit exactly once per trial (12 fits). Per trial and candidate the report records rows, cumulative fits, cumulative rows and wall-clock seconds, plus the best-so-far validation curve for each prefix of the schedule. No test rows are read.
3. **Choice.** Highest mean (over trials) of mean(clean, perturbed validation balanced accuracy). Ties go to the earliest candidate, so baseline wins ties. The selection record and its hash are frozen here.
4. **Final refit.** All 800 train rows, fixed fresh seeds `gate-final|name|k`. If the winner is not baseline, the baseline is also refit on all train. Total fits = 12 + 1 (baseline wins) or 12 + 2.
5. **Test.** Only now are the 400 bundled test rows used: clean, perturbed, and four stress conditions, winner vs baseline, with per-class confusion matrices (both models), sign counts, and every winner error ranked by margin (predicted score minus true-class score).

## Dashboard

Responsive down to 320 px (tables scroll inside wrappers). Controls: condition, confusion model, true-class filter, predicted-class filter, number of errors shown. Each error card draws the 8 ordered (possibly transformed) points; the dashed link shows order only, with no pen-lift assumption. All DOM is built with `textContent`/`createElement`. A load error clears the page and disables both exports, so stale data cannot be downloaded.

* `id=export` downloads the JSON report.
* `id=model` downloads the model JSON (weights, feature contract, config, train/config/weights hashes, integrity digest).

## Model and parity

`predict.py` imports nothing from the app. It rejects: duplicate JSON keys, NaN/Infinity/overflowing numbers, non-numeric or out-of-bounds weights, wrong shape or schema, a changed feature contract, hash mismatches and an integrity digest mismatch; the CSV must be unlabeled, exactly 16 plain integers 0..100 per line, with no blank interior lines. Duplicate CSV rows are allowed. Parity on all 400 bundled test rows is computed server-side (independent predict.py logic vs in-process model: label mismatches and max score difference) and in the browser (labels recomputed from the downloadable weights). Tests also run the CLI end to end.

## Limitations

* Trials resample one pool; they are not independent populations, and no independence is claimed. Test conditions reuse the same 400 rows.
* Perturbations and stress transforms are synthetic. Differences of a few points are within noise.
* The integrity digest detects modification, not forgery (anyone can recompute it).
* The browser check compares labels only; exact scores are checked in Python.
* Timings are single-process wall-clock.

## Attribution and license

Authored by Claude Code. Data: Alpaydin & Alimoglu, UCI Pen-Based Recognition of Handwritten Digits, doi:10.24432/C5MG6K, licensed CC BY 4.0.
