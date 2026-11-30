# BuildCal ML 🎯

**Does a classifier's confidence match its errors?** BuildCal is a local probability-calibration lab on fictional CI builds. Train a random forest, fit a separate sigmoid calibrator, inspect reliability bins and compare probability scores. Explore the tradeoff between retaining confident predictions and sending the rest for hypothetical review.

The fixed experiment has an instructive negative result: **sigmoid calibration slightly worsened Brier score, log loss and ten-bin ECE**. The project keeps those measured results rather than promising an improvement. “Calibrated” names the fitted method, not a certification of reliable probabilities.

No real repositories, CI logs or build services are connected. All records are original synthetic data. No paid API, GPU, hosted database or pretrained download is needed.

## Run locally

Tested on Linux with Python 3.12.14. Windows/macOS execution has not been verified.

```bash
git clone https://github.com/AdarshVasth/buildcal-ml.git
cd buildcal-ml
python -m venv .venv
```

Activate using `source .venv/bin/activate` on Linux/macOS, or `.venv\Scripts\Activate.ps1` in Windows PowerShell. Then:

```bash
python -m pip install -r requirements-tested.txt
python -m streamlit run app.py --server.address 127.0.0.1
```

Open the localhost URL printed by Streamlit. Change four fictional pre-build features to compare raw and calibrated failure probabilities. Move the confidence cutoff to see retained counts, coverage and retained error on held-out rows. Inspect reliability-bin counts and download the comparison JSON. No build is approved, blocked or modified.

`requirements-tested.txt` pins the verified environment; `requirements.txt` supplies supported ranges. Initial installation needs internet, then generation, model fitting and demo use are local. Streamlit usage telemetry is disabled. Training is cached in process memory. There are no user uploads, credentials, external model calls or model-pickle loading.

## What is learned

1. A `RandomForestClassifier` fits the binary `failed` label on 4,000 training rows. It has 100 trees, maximum depth 7, minimum 3 samples per leaf, seed 7 and one worker. The four feature columns are selected explicitly; outcome and row IDs never enter the feature matrix.
2. `CalibratedClassifierCV(FrozenEstimator(forest), method='sigmoid')` fits a logistic sigmoid mapping from the forest's probabilities to observed outcomes on **1,500 separate calibration rows**. `FrozenEstimator` prevents calibration fitting from refitting the forest.
3. Both versions predict the same **1,500 untouched test rows**. Test labels fit neither the forest nor the sigmoid. No cross-validation or ensemble of calibration folds is claimed: wrapping an already fitted model uses the provided calibration partition.

Prediction is failure=1 when probability is at least 0.5. Retain a prediction when `max(p, 1-p) >= cutoff`, with inclusive ties. Coverage is the retained fraction; retained error is the fraction of retained predicted labels that are wrong. If no predictions remain, retained error is **undefined/null**, not zero. This is a learning control, not a validated operational policy.

## Original simulation and partitions

Separate deterministic generators create training (seed 17), calibration (23) and test (31). Their generated row IDs are distinct. There is no actual time-series split because there are no real timestamps or linked builds.

| Pre-build feature | Synthetic range |
|---|---:|
| changed_files | integer 0–60 |
| dependency_updates | integer 0–8 |
| recent_failures | integer 0–5, representing previous builds |
| coverage_percent | integer 20–100, representing previous coverage |

The generator draws features independently, then uses an original illustrative rule:

```text
logit = -2.5 + 0.035*changed_files + 0.22*dependency_updates
        + 0.45*recent_failures - 0.025*(coverage_percent - 50)
        + 0.7*(changed_files > 35 and dependency_updates >= 4)
p = 1 / (1 + exp(-logit))
failed ~ Bernoulli(p)
```

The latent rule is used only to generate labels, not to supply predictions or an oracle probability to either model. The returned fitting tables contain only features and one realized binary outcome. This deliberately simple distribution is **not a model of real software reliability**.

## Actual benchmark

Run `python evaluate.py` to retrain and regenerate the four known files in `data/`. At cutoff 0.8, measured 2026-11-30:

| Model | Brier ↓ | Log loss ↓ | ECE (10 bins) ↓ | Accuracy | Retained / 1500 | Coverage | Retained error |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw forest | 0.179388 | 0.537646 | 0.038827 | 0.7400 | 445 | 0.2967 | 0.1348 |
| Sigmoid calibrated | 0.180106 | 0.540992 | 0.051198 | 0.7427 | 686 | 0.4573 | 0.1531 |


Brier, log loss and ECE were worse after calibration in this fixed sample, while classification accuracy changed slightly. The calibrated version retained more rows and also had a higher retained error at the same confidence cutoff. These retained subsets differ; their errors do not compare methods at matched coverage. This is one run without significance tests or confidence intervals. No universal conclusion about sigmoid calibration is supported.

### Metrics and interpretation

- **Binary Brier score:** `mean((p-y)^2)`, using the conventional 0–1 scale (`scale_by_half=True`). It measures probability quality, including both calibration and discrimination/resolution; it is not a pure calibration-only score.
- **Log loss:** average negative log probability assigned to the observed class; the library handles numerical clipping. Lower is better. Very confident wrong predictions are penalized heavily.
- **Accuracy:** correctness after the 0.5 cutoff. A higher accuracy does not imply better probabilities.
- **ECE:** ten fixed equal-width bins. For each nonempty bin, compare its average failure probability with its observed failure rate; take the absolute gap and weight by bin count / total. Empty bins are displayed with count zero and undefined means. Probability 1 belongs to the last bin; other bins include the left endpoint and exclude the right.

ECE depends on binning and sample size and can miss within-bin problems. Reliability points are descriptive, with no uncertainty bars or proof of calibration. Exploring or choosing cutoffs from these test results turns the test set into a validation set; evaluate a final choice on fresh independent data. No setting was chosen by searching these test metrics.

## Architecture

- `model.py`: original simulator, bounded input checks, forest and frozen-base sigmoid fitting, reliability bins, selective metrics and evaluation.
- `app.py`: cached training, profile controls, probability comparison, metrics/bins, reliability scatter plot and JSON export.
- `evaluate.py`: deterministic benchmark and original sample artifacts.
- `data/`: measured metrics, sample train/test rows and reliability-bin table; see provenance notes.
- `tests/`: hand-calculated scores, bin edges/counts, empty retention, outcome-dependent learning, disjoint fitting partitions, actual forest fit-call counting and interface reruns.
- `docs/LEARNING.md`: short student guide and internship questions.
- `docs/VALIDATION.md`: checks performed and limits of verification.

## Reproduce checks

```bash
python evaluate.py
python -m pytest -q
python -m pip check
```

Recorded runs used `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1` to limit numerical-library threading overhead. Timing and floating-point details may vary across platforms and future dependency versions.

## Limitations

The demo uses a fixed numeric schema and independent synthetic rows, without missing values, repository groups, repeated builds or temporal drift. Real CI validation needs representative historical logs, pre-outcome feature availability, time/group-aware splits and attention to changed codebases. Calibration cannot restore missing information, fix arbitrary distribution shift or establish causal effects of features. No uncertainty intervals, fairness evaluation, multiclass calibration, threshold optimization, model persistence or production integration is included. “Confidence” is the model's predicted class probability, not a confidence interval. No real CI experiment, public deployment or Windows/macOS test is claimed.

## Sources and rights

Current APIs checked on 2026-11-30 against official [RandomForestClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.RandomForestClassifier.html), [CalibratedClassifierCV](https://scikit-learn.org/stable/modules/generated/sklearn.calibration.CalibratedClassifierCV.html), [FrozenEstimator](https://scikit-learn.org/stable/modules/generated/sklearn.frozen.FrozenEstimator.html), [Brier score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html), [log loss](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.log_loss.html) and [Streamlit AppTest](https://docs.streamlit.io/develop/api-reference/app-testing/st.testing.v1.apptest) documentation.

All project code and synthetic data are original and MIT licensed. No real logs, personal files, credentials, proprietary assets or third-party datasets are included.
