# Appendix A.1 · Which earlier observations reach the scorer?

Run `python reproduce.py` from this directory with Python 3.8 or later. It prints JSON and exits successfully when the Harrison, single-alert and Wilson readouts agree with `expected.json`. The check uses the standard library and reads only the bundled inputs.

| Comparison | Recomputed result |
| --- | --- |
| Harrison 001195, three retrospective 2% record-budget queues | The recent 10 events all belong to the current session. Of 9,283 earlier host observations, 9,232 came from other sessions. Context-only, 1-hour, 24-hour and full-prefix fits admit the session in 1, 3, 3 and 3 seeds. Zeroing this session’s history removes both additional admissions. |
| AIT single-alert sessions, original 4/2/2 fits | All 14 positives among 3,399 sessions have at least one same-scene, same-signature negative. Across the 12 mixed groups, ordering credit is 57.45% for current inputs, 82.42% for host history and 82.34% for AUGUR. Host history improves nine groups, lowers two and ties one. The three arms retrieve 17, 44 and 52 of 140 positive appearances at the retrospective 1% false-positive budget. |
| Same-signature history | An earlier matching session closed within 36 hours for 10 of the 14 positives and 113 of the 122 matched negatives. The previous matching alerts for Wilson 000376 and 000382 occurred 1,851 and 799 seconds earlier. |
| Wilson, validation-frozen 4/2/2 cutoffs | The current arm misses both positives in all ten runs. Host history retrieves each positive ten times. Both matched negatives stay outside both queues. The four sessions have a 49-character DNS query-label length and a filename marker. |
| Wilson, five normalized 6/1/1 activity-window refits | For 000376, the 12-hour, 24-hour and full-prefix fits retrieve the session in 0, 1 and 4 seeds. For 000382 the counts are 2, 1 and 4. The maximum first-observation ages decode to 29.76 and 30.06 hours. Both 36-hour activity readouts equal the full-prefix values. Both sessions have zero admissions at all five listed settings of the separate original-expression joint-window fits. |

## What the check reads

- `census.csv` records the positive and negative counts for each scene–signature group in `singleton_prior_sessions.csv`. `members.csv` gives the 136 mixed-group sessions, their policy labels and elapsed seconds since an earlier matching session closed. A blank denotes no earlier match. For a multi-alert earlier session, elapsed time since close is a lower bound on the matching alert’s age.
- `ranks.csv` projects the original matched scores onto those sessions’ ten held-out appearances. Dense ranks preserve ties. The script compares each positive with each negative in the same group, fold and seed, credits ties by half, pools the comparisons within each group and averages groups equally. At each session’s score, `neg_ge` counts all scene negatives scoring at least that highly. Admission includes the complete tie group when this count fits the allowance of one negative per hundred, rounded down.
- `harrison.json` retains the recent-context membership flags and prior counters from the Harrison representative-event trace. Its seed-level selections come from the action-window comparison and the zero-history intervention on the added selections. The trace describes one alert and the queue decisions are made at session close.
- `wilson_frozen.csv` contains the four sessions’ decisions at the validation cutoffs. `wilson_windows.csv` retains background counts at each positive’s score for the separate retrospective 6/1/1 fits. `wilson_readouts.json` contains the DNS shape, preceding same-signature alert intervals, scaled first ages and indices of channels that differ from full history. The 36-hour equality is a feature comparison. It does not require a five-seed 36-hour fit.

## Source and reproduction boundary

The original 4/2/2 scores and validation cutoffs are in the repository’s `portable/data/matched_controls.zip` (SHA-256 `390f3669792c503eb327522c9a4b0572139fcab8b1287a6d288178c072c2a19e`). The projections also use the archived singleton census, event-level case traces, DeepCASE window and intervention results, normalized Wilson activity readouts and predictions, and original-expression Wilson refit predictions. `prepare_inputs.py --help` lists the seven path arguments for rebuilding these projections from the research archives with NumPy. Fit reproduction additionally requires the upstream data and training pipeline. The archive inputs are described in the code by filename.

The author-produced inputs contain only derived counts, ranks, case indicators and readout summaries. The AIT publisher’s terms apply to the source dataset. [AIT-ADS](https://zenodo.org/records/8263181)
