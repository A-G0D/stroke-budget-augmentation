# Stroke Budget

Pen-trajectory augmentation selection on the UCI *Pen-Based Recognition of Handwritten Digits* data. Python 3.12, standard library only. Authored by **Claude Code**.

## Bundled data and license

The bundled `pendigits.tra` and `pendigits.tes` are whitespace-normalized subsets from <https://archive.ics.uci.edu/dataset/81> selected as described below. Each line is 16 integers (8 ordered x,y pairs, 0..100) followed by the digit 0..9; spaces are allowed.

- Dataset: E. Alpaydin and F. Alimoglu, *Pen-Based Recognition of Handwritten Digits*, UCI Machine Learning Repository, doi:[10.24432/C5MG6K](https://doi.org/10.24432/C5MG6K).
- License: **CC BY 4.0**. Attribution is required when you redistribute the data or derived results. The dashboard and exported JSON carry the attribution.
- This code is under the MIT `LICENSE` file supplied with the project. The data files are not covered by it.

## Usage

    python3 app.py --bench        # compact JSON, budget 4 (or: --bench 2)
    python3 app.py 8000           # dashboard at http://127.0.0.1:8000/
    python3 -m unittest -v        # tests (synthetic data; real-data test runs if files are present)

The server binds only to `127.0.0.1`, checks the `Host` header, sets a hash-based CSP, and the page builds the DOM with `textContent` and SVG attributes only. The app opens no outbound connections, spawns no subprocesses, and never writes files.

## Method

1. **Retained rows:** first 80 per class from `pendigits.tra` (800), then first 40 per class from `pendigits.tes` (400), in file order. Rows whose 16 coordinates exactly duplicate an already retained row are skipped, train first and then test. Whitespace is normalized.
2. **Split:** a deterministic stratified split of the 800 training rows into 600 fit and 200 validation (20 per class).
3. **Model:** multiclass ridge regression through the normal equations (31 features: scaled coordinates, 14 consecutive deltas, bias; fixed ridge strength, never tuned; Gauss-Jordan solve).
4. **Candidates, in predeclared order:** `baseline`, `rotation`, `jitter`, `combined`. The `baseline` is the unaugmented fit with the identical model. Augmentation uses the fit rows only. The **fit budget** (1..4, default 4) is the *total* number of `fit()` calls, baseline included, and uses the first N candidates: budget 1 is the baseline alone, budget 4 is baseline plus three augmentations. The baseline is trained exactly once, is eligible to win, and the same fitted model serves as the test-time reference.
5. **Selection:** the highest mean of clean and fixed-seed perturbed validation balanced accuracy. Ties go to the earliest candidate, so the baseline wins ties (augmentation must beat it strictly). Selection sees no test or holdout data. The selection hash covers only fit and validation information.
6. **After freezing**, baseline and winner are evaluated on the untouched test set: clean, perturbed (a seed disjoint from validation), and four harder artificial stress transforms. For each condition the app reports clip fraction, accuracy, balanced accuracy, paired wins and losses (baseline wrong and winner right, and the reverse), an exact two-sided sign-test p-value, and per-class errors. SVG trajectories of failing examples show the ordered samples without assuming pen lifts.

The dashboard shows the actual fit work (fits, rows, approximate multiply-adds) and SHA-256 hashes of the fit, validation and test sets and of the selection.

## Replacement holdout

Choose a file in `id=file` to POST it to `/api/evaluate?budget=N` as `text/plain` (also scriptable with `curl --data-binary`). Limits: at most 800 rows and 80 KiB. The upload is rejected if it is malformed, overlaps any of the 800 training-pool rows, contains duplicate rows, or is missing a class. Changing the holdout can never change the selection, and the tests check this. `GET /api/demo?budget=N` serves the bundled test. The `id=export` button downloads the current result as JSON and is disabled while a result is stale or loading.

## Limitations

- The data subset is small: 600 fit, 200 validation and 400 test rows. Differences of a few points are within noise, and the sign test is a paired check, not a guarantee.
- Validation perturbations and stress transforms are synthetic and not real writer variation. Clipping to 0..100 truncates distortions, and the clip fraction is reported per condition.
- Ridge regression is a deliberately cheap linear model, so absolute accuracy is below that of stronger classifiers.
- The 8-point resampled samples carry no pen-lift information; none is assumed or drawn.
- The selection is only as good as the predeclared candidates (the baseline plus three augmentations). Budget 1..4 trims the candidate list but does not search a space. At budget 1 the winner is trivially the baseline, so the test comparison is baseline versus itself (no wins or losses).
- Single-process server meant for local use. Uploaded data is held in memory only for the request.
