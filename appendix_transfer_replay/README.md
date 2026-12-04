# Cross-environment admissions and Vista shift queues

Run the following command from this directory with Python 3.8 or later. It reads four bundled CSVs, prints the recomputed results as JSON, and exits with a nonzero status if they differ from `expected.json`. It uses the Python standard library and runs offline.

```sh
python reproduce.py
```

## Cross-environment history comparison (Appendix A.4)

Each row of `data/transfer_admissions.csv` represents one positive session in one held-out environment at one training seed. Anonymous session keys are local to their environment. The roster contains all 26 labeled positive sessions, including sessions never admitted. A one records admission under the 5% alert-record allowance for the session's sensor. Each experiment held out one of four environments, fitted on the other three, took the highest alert score within each session, and considered whole sessions in descending score order. A session entered review when its alert count fit the remaining allowance.

The four columns share the five sensor risk signals. They add, successively, host history, marginal rule history, and the history of the host–rule pair. Each key contributes presence, count, and time since first and last occurrence. The verifier counts selected positives within each environment and seed, averages over the five seeds, and sums the four environment means. In column order the totals are 12.0, 8.2, 12.2 and 12.4 positive sessions per seed. The indicators preserve the session-level comparisons across models. The upstream public sensor streams are described in the [CATS study](https://arxiv.org/abs/2609.02465).

## Vista replay (Appendix A.2)

`data/vista_reviews.csv` lists each scorer's ten selections in each of two partial eight-hour shifts. The current-session, host-history and full scorers were frozen before scoring this Thursday Suricata replay. Anonymous session keys are consistent across scorers. `flow_status` records whether any alert in the session matched an attack-labeled flow. `stages` records only stages satisfying the narrower attribution rule below. The verifier intersects the two sets of 20 host-history and full-model reviews. They share 19 sessions, and each scorer's one exclusive review contained only benign flows.

`data/vista_positive_ranks.csv` gives the alert count and all three within-shift ranks for each of the four sessions with attack-flow evidence. One alert in the early infiltration stage ranked below the ten available places under each scorer. A second session from that stage reached review in every queue. The verifier checks each top-ten rank against the ledger and finds the first shift in which each scorer admitted evidence from each stage.

`data/vista_stage_roster.csv` lists all seven scheduled stages on this exercise day and the number of qualifying alerts in the sensor snapshot for each. A qualifying alert had a unique corrected flow match by alert time and bidirectional five-tuple, with attack class, endpoint roles and scheduled time in agreement. The early Vista operation contributes one stage across its time blocks. Its two late operations have separate stage keys. Three stages had qualifying alerts, and all three first entered every review queue at the second shift close. These counts describe stages in a single exercise. The alert count in the rank table includes every alert in the session. The stage roster counts only alerts meeting the stage attribution rule. [Exercise schedule](https://www.unb.ca/cic/datasets/ids-2017.html) · [Suricata replay](https://github.com/ShashwatAdh/Evolution-and-Diversity-of-IDS) · [Corrected flow labels](https://intrusion-detection.distrinet-research.be/CNS2022/CICIDS2017.html).

## Projection from archived results

The replay starts with derived session admissions, reviewed ranks, and aggregate stage attribution. Model training, score generation and the alert-to-flow join precede these inputs. `prepare_inputs.py` documents how the CSVs were projected. To regenerate them from an existing set of research exports, pass the transfer export directory, Vista replay directory, Vista matching audit JSON, and an output directory in that order. Ordinary verification uses only the bundled CSVs.

| Archive input | Retained fields |
| --- | --- |
| Transfer `source_session_labels.json`, `source_per_seed.csv` | Positive-session membership by environment, model and seed |
| Vista `reviewed_sessions.csv` | Anonymous session key, scorer, shift number, rank, flow status and stage attribution |
| Vista `positive_session_ranks.csv` | Anonymous key, alert count, stage and three ranks |
| Vista `matching_audit.json` | Published stage keys and aggregate qualifying-alert counts |

## Rebuilding the Vista queues from scores

The same command also starts with the frozen three scores for each of 55 candidate sessions, their end times relative to the first eight-hour UTC shift, stable tie order, and alert counts. It applies the 300-second delay, drops the two candidates still open at the end of observation, and ranks the 23 and 30 eligible candidates in their respective shifts. All 60 positions across the three scorers must have the same session as the sealed review list. Each scorer dispatched 23,883 alerts. No flow labels enter this dispatch. The subsequent stage audit begins at the archived alert-to-flow assignments. To re-export the score projection, run `python vista_scores.py --project ARCHIVED_REPLAY_ROOT --output projected.csv` against the original session roster, scores and review tables.
