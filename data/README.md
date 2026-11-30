# Data provenance

All data comes from the original `simulate()` function in `model.py` and is MIT licensed. There are no actual CI logs, repository names, developer identities or external datasets.

- `sample_train.csv`: first 100 rows of the 4,000-row fitting partition (seed 17). Four fictional pre-build features and the realized binary `failed` label.
- `sample_test_predictions.csv`: first 100 of 1,500 test rows (seed 31), with raw and sigmoid-calibrated predicted failure probabilities. CSV probabilities are rounded to six decimals.
- `reliability_bins.csv`: all ten equal-width bins for each model, based on the full test partition. Empty-bin means are blank/undefined, not zero.
- `metrics.json`: actual measured results on all 1,500 test rows at cutoff 0.8, using full precision. Includes row counts for train/calibration/test.

The 1,500-row calibration partition (seed 23) and full fitting/test arrays are regenerated in memory; samples are compact inspection artifacts, not the entire training dataset. Row labels such as `s31-0` are generated indices. `python evaluate.py` rewrites only these four known files. The app/tests use the generator, not predictions or test labels from audit CSVs as fitting inputs.
