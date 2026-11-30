# Verification record — 2026-11-30

Verified locally on Linux / Python 3.12.14. Exact installed versions are in `requirements-tested.txt`: scikit-learn 1.9.1, Streamlit 1.67.0, NumPy 2.5.5, pandas 3.1.1 and pytest 9.2.0.

Performed:

- Actual forest fitting on 4,000 rows and sigmoid calibration on 1,500 separate rows; evaluation on 1,500 held-out rows using `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python evaluate.py`. Committed metrics include the negative calibration result.
- `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m pytest -q`: **12 passed**. Checks include manual Brier/log-loss/ECE values, probability-bin edges and empty bins, confidence boundaries and undefined error at zero coverage, invalid inputs, actual forest fit-call counting through calibration, fitting partition separation, data-dependent predictions, unchanged forest trees and Streamlit control reruns.
- `python -m pip check`: no broken requirements.
- `python -m compileall -q model.py app.py evaluate.py tests`: passed.
- Started Streamlit on loopback; `/_stcore/health` returned **HTTP 200, ok**; terminated the server afterward.

Not performed: manual browser visual audit, public deployment, real CI validation, confidence intervals, significance testing, repeated-seed study or Windows/macOS execution. AppTest validates Python-side interface behavior, while the health probe verifies server startup. No claim is made that the fitted sigmoid guarantees calibration or improves probabilities; its metrics worsened in this fixed synthetic test.
