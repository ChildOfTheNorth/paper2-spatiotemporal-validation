# Paper 3: locked RKI as-of backfill evaluation (2026-12-03)
PRE-OUTCOME artifact SHA256 (full frozen protocol): 28fe26359383f0219588ed0dfbbd19870bbdac4faefed018f79d9491d6f734b1
PRE-OUTCOME Python executable SHA256: 8357b5ae9b5e89c65fa920058dd1d205c715c6b2b5c93b7b0a99a52e50325df4
Full dated protocol and executable were created in the research working directory before fetching additional RKI source vintages. This Git commit is timestamp evidence.
Already examined: nine Monday RKI snapshots Sep 6 through Nov 1 2021.
NOT yet viewed: RKI dated Monday snapshots Nov 8 2021 through May 2 2022.
Only official RKI SARS-CoV-2-Infektionen_in_Deutschland_Archiv data, 16 federal states and Meldedatum Monday-Sunday weekly case totals, NeuerFall != -1.
Forecast-issue dates 2021-11-08 to 2022-02-28 Mondays. Inputs are exact issue-date vintage latest complete week (issue-1week); h = 1,2,4 target weeks after issue.
Target reference: snapshot from target Monday + 5 weeks, exactly 4 completed weeks after the target week end, not eventual final truth.
Primary compare: as-of persistence vs backfill-multiplied persistence. For every issue, backfill factors estimated exclusively from already matured prior report-week pairs, initial snapshot w+1wk and matured snapshot w+5wk, BOTH at or before issue. Shrunk per-state median log ratios toward pooled median with weight n/(n+8), capped log factor +/- log(1.5). No test label tuning. Infeasible later-vintage persistence is strictly descriptive.
Primary metric: paired MAE difference on log1p(state weekly counts). Issue-block circular bootstrap block 4 weeks 5000 draws seed 20261203, exploratory 95% interval. Secondary: nowcast error of latest completed reporting week, state heterogeneity, Nov-Dec vs Jan-Feb.
All input/outcome chronology and state coverage audited. Reject missing data (never zero-fill). Do not alter code or model after inspecting newly retrieved outcomes.
This is a time-forward evaluation extension after extensive earlier model exploration, not pristine prospective forecasting.
