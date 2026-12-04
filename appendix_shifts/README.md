# Appendix A.3 · First feasible eight-hour shift

Run `python reproduce.py` in this directory. The script uses the Python 3.8+ standard library, prints the results as JSON and exits with an error if they differ from the archived reference.

Each session became eligible 300 seconds after its last record. At each eight-hour UTC shift close, a scene could spend 5% of that shift’s eligible record volume, rounded down. The allowance expired after the shift. A case first became affordable when any eligible whole session carrying its tags fit that shift’s allowance.

Fourteen of 16 cases were affordable in their first shift with tagged evidence. The two delayed cases both involved DNS exfiltration. Harrison’s cheapest eligible session cost 440 records against an allowance of 428. Santos’s cost 462 against 407. Each became affordable one shift later.

All three scorers first presented every case in its first affordable shift. Each scorer matched 80 of 80 appearances under 6/1/1 (16 cases × 5 seeds), and 160 of 160 under 4/2/2 (16 × 5 × 2 holdouts). The same cases recur across seeds and holdouts.

## Inputs and scope

- `data/eligible.csv` projects the 11,482-session AIT `cohort.csv` to one row per scene and eligible shift. It contains all eligible record volume and the costs of tagged sessions for each of the two cases. Case A is the intranet intrusion and B the file-share DNS exfiltration. A session can contribute to both cost lists. Shift indices are relative to each scene’s first eligible shift and preserve gaps.
- `data/first_reviews.csv` projects the 720 archived `first_case_review.csv` rows to 240 case appearances, with one first-review shift per method. The script reconstructs affordability from the cost lists and compares each recorded first review with that bound. Replaying the score ordering within each shift requires the original queue inputs.
- `expected.json` contains the reference counts from the archived `shift_summary.json` and the two costs and allowances from `case_feasibility.csv`. With the original inputs, `python prepare_inputs.py cohort.csv first_case_review.csv regenerated` recreates the two CSVs.

The inputs are derived research summaries. Source alert data remain subject to the publisher’s terms. [AIT-ADS](https://zenodo.org/records/8263181)
