# Learn BuildCal in about one hour

## 1. Probability versus classification (10 minutes)

Run the interface and compare raw and calibrated probabilities for one fictional build. Both may predict the same class despite giving different probabilities. What additional information does a probability provide? Why does an estimated 80% failure probability not prove that one specific build will fail?

## 2. Trace the three partitions (10 minutes)

Read `setup()` and `fit()`. The forest learns from training labels; the sigmoid learns from separate calibration labels; test labels evaluate both. Explain why fitting the sigmoid on the forest's own training predictions can be optimistic. Inspect the test that counts exactly one forest fitting call through the whole calibration process.

## 3. Recalculate scores (10 minutes)

For labels [0,1] and failure probabilities [0.2,0.8], Brier score is (0.04+0.04)/2 = 0.04 and log loss is -log(0.8), about 0.2231. Accuracy is 100%, but the probability scores are not zero. Why? Find the hand-calculation test.

## 4. Understand reliability bins (10 minutes)

A bin with predictions averaging 0.7 and observed failure rate 0.5 has a gap of 0.2. ECE weights that gap by the bin's share of rows. Inspect counts beside the chart. Why are small bins noisy? Why might a low ECE hide errors within bins? What changes if you use five bins instead of ten?

## 5. Explore retention honestly (10 minutes)

At cutoff 0.8, retain p≤0.2 or p≥0.8. Compare coverage and retained error. At cutoff 1.0 this fixed test sample retains nothing, so error is undefined. Explain why reporting zero would mislead. Why is comparing errors at unequal coverage different from a matched-coverage comparison?

## 6. Explain the negative result (10 minutes)

Read `data/metrics.json`. Calibration slightly worsened all three probability diagnostics here. Think about finite calibration data, a restrictive sigmoid mapping and sampling variation. Do not tune until the displayed test improves; that would reuse the test as validation. The goal is a truthful experiment, not a guaranteed win.

## Small follow-up exercises

1. Repeat the fixed protocol across independent seeds and report variability, including worsening runs.
2. Compare calibration methods using a validation partition, then evaluate once on a separate final test partition.
3. Compare retained errors at matched coverage, using thresholds selected away from the final test set.
4. Later, study time/group-aware evaluation before using real repository logs. Confirm every feature would be known before the predicted build outcome.

## Internship explanation

“I built a local probability-calibration experiment with a random forest and a separately trained sigmoid calibrator. I used disjoint train/calibration/test data, verified the forest was frozen during calibration, and tested metric arithmetic and empty-review cases. Calibration worsened the fixed synthetic probability metrics, so I documented that result rather than claiming improvement.”

Be ready to answer: What is calibration? Why isn't accuracy enough? Why are three partitions needed? What does FrozenEstimator do? Is ECE a guarantee? What does an empty retained set mean? How would distribution shift affect the result?
