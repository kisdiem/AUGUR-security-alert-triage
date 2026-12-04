# From archived alert scores to cross-environment session queues

Run `python reproduce.py` in this directory with Python 3.8 or later. It prints the environment-specific session average precision (AP), the four-environment macro AP, the positive sessions admitted, and the record expenditure. It checks every session peak and admission flag against its archived reference and checks the aggregates against `expected.json`. Verification runs offline with the Python standard library.

| Scorer | Macro session AP (%) | Mean positive sessions reviewed | Mean alerts spent |
| --- | ---: | ---: | ---: |
| CATS with training-selected windows | 67.84 | 12.0 | 1,871 |
| Five-signal forest | 64.12 | 12.0 | 1,872 |
| AUGUR (five signals with host, rule and host–rule history) | 71.01 | 12.4 | 1,872 |

## What is checked

The seven sensors contributed 48,792 scored alerts in 3,287 sessions across AIT-ADS, DEDALE, SOCBED and APT29S2. The scorer fits held out one entire environment at a time. The CATS scorer is deterministic within a fold, and each forest was fitted with five seeds. There are 11 distinct archived score arrays per sensor and 77 in total. Applying the three scorers across five seeds reproduces 49,305 session peaks and their associated review decisions. The deterministic CATS predictions recur in each seed comparison.

The verifier takes the maximum alert score in each session. It computes the review allowance as the floor of 5% of the stream's alerts, ranks sessions by decreasing peak, and skips a session when its full alert count exceeds the remaining balance. Anonymous session numbers preserve the archived tie order within each sensor. AP admits all equal scores at one threshold. The script averages AP over sensors and seeds within each environment, then averages the four environment values. Positive admissions and record expenditure sum over sensors before averaging over seeds.

`score_inputs.zip` contains two score tables per sensor. The alert table associates an anonymous session with 11 prediction columns. Rows are regrouped by session and score. This removes original timestamps and ordering while preserving membership, costs, and every peak. The session table supplies the session label, archived cost, peak and admission for each scorer and seed. The verifier recomputes each cost from its member count. These numeric outputs support replay from model predictions onward. The separate `appendix_transfer_replay` module compares the intermediate host and marginal-rule ablations.

## Source and scope

`source_manifest.json` records the research archive's source revision and SHA-256 for each upstream sensor ZIP, held-out and training sensors per fold, and the training-selected CATS weights and windows. Risk columns follow rule level, accumulation, variety, rarity, and aperiodicity order. Rule level has no window. The upstream authors host the seven original sensor archives. The pinned repository tree lists no LICENSE or COPYING file. This bundle contains derived experimental scores, session memberships, costs and evaluation labels. Original alerts remain at the author's dataset site. [Pinned CATS dataset directory](https://github.com/962012d09b/cats/tree/628cf48a6f569cafc463f47d512bc626d0ac366a/datasets) · [CATS paper](https://arxiv.org/abs/2609.02465).

For readers with the experiment exports, `prepare_inputs.py` regenerates the projection using NumPy. Pass the archived membership CSV, the directory containing the 77 score arrays under `scores/` and the matching `session_scores.csv` and fold-fit JSONs, the upstream data manifest JSON, and a destination directory. Standard verification starts directly from the bundled projection.
