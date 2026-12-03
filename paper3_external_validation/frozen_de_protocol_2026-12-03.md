# Paper 3 external Germany assessment: frozen before downloading outcomes
Frozen-local timestamp: 2026-12-03T20:41:06.113565+00:00
Protocol file SHA256: 457af0a5b09bf57a3a0c0d8d44c1021e4c2c0325ee19b358a474cdb9a47b0c80

Source: asjadnaqvi/COVID19-European-Regional-Tracker, 04_master/csv_nuts/germany_data.csv.
Use daily cases, 7-day ISO weeks (Monday start), rolling 14-day population rates, only complete days and all GISCO 2021 NUTS3 children within each NUTS2. Exclude negative or nonfinite counts, no imputation.
Train pooled 15-country ECDC panel with forecast origin AND target before 2021-06-07.
Features: 8 lagged log1p rates t-1..t-8, four-lag standard deviation, lag1-lag4.
Model Ridge(alpha=12.0, training-median imputer); LightGBM(130 trees, max_depth=4, num_leaves=15, learning_rate=.055, min_child_samples=18, reg_lambda=1, seed=2026); persistence=lag1; four-week mean.
External country: Germany only. Evaluation origins 2021-09-06 through 2022-01-03; horizons 1,2,4. Germany targets unseen when this protocol was authored.
Primary outcome log1p-rate MAE, primary comparison Ridge vs persistence, matched region-origins and paired 4-week origin-block interval.
Minimum 4 eligible regions and 8 test origins; else INSUFFICIENT_EVIDENCE.
No model or definition tuning on German external labels. Explicit revised retrospective cross-source stress test, not a real-time prospective forecast.
The earlier 15-country and six-country ECDC data have already been examined; they are development evidence, not confirmatory untouched tests.
