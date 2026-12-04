# Appendix A.3 · AIT queue changes

From this directory, run the following command with Python 3.8 or later. It computes the counts, checks them against the archived reference in `expected.csv` and prints one CSV row per seed. It uses only the standard library. A mismatch exits with an error.

```sh
python reproduce.py
```

The comparison uses AUGUR and its matched host reference in the AIT 4/2/2 rotation. Each original test queue admitted whole sessions under a 5% record allowance. For each seed and method, the script pools positive admissions across all eight folds, then forms sets of session IDs, (scene, event tag) pairs and (scene, case) pairs. Gain counts units found only by AUGUR, loss counts units found only by the reference, and shared counts units found by both.

| Seed | Sessions (gain / loss / shared) | Scene–steps (gain / loss / shared) | Scene–cases (gain / loss / shared) |
| ---: | ---: | ---: | ---: |
| 42 | 61 / 37 / 148 | 4 / 4 / 37 | 0 / 0 / 16 |
| 1337 | 59 / 48 / 135 | 1 / 3 / 36 | 0 / 0 / 16 |
| 2025 | 57 / 47 / 146 | 5 / 0 / 37 | 0 / 0 / 16 |
| 31415 | 49 / 68 / 142 | 5 / 3 / 36 | 0 / 0 / 16 |
| 8675309 | 53 / 52 / 156 | 2 / 0 / 36 | 0 / 0 / 16 |

Subtract loss from gain to obtain the plotted net changes. Pooling folds counts a repeated session or label once per seed. A case is covered when an admitted session contains at least one record tagged for that case. The counts measure evidence available for review. Analyst recognition and investigation time were unmeasured.

## Input lineage and scope

- `data/admissions.csv` contains 2,792 positive session admissions from the archived `admissions.csv.gz`, filtered to rotation 422 and arms `augur` and `host_reference`. The rows preserve the seed, test fold, method and a stable session alias.
- `data/session_labels.csv` projects the archived `session_case_map.json` onto the 334 distinct sessions in those admissions. It retains a scene alias, the AIT event tags and the research case assignments. A pipe separates multiple labels. Within each scene, case A denotes the simulated intranet intrusion and B the file-share DNS exfiltration. `dnsteal` supplies evidence of B and the other nine observed tags supply evidence of A. [AIT-ADS dataset](https://zenodo.org/records/8263181) · [AIT study, Section 3.1](https://www.skopik.at/ait/2024_cset.pdf)
- The reference table above comes from `paired_changes.csv`, using rotation 422, fold 0 (union across folds) and comparator `host_reference`. With the three original archive files, the optional command below regenerates both CSVs in a new directory and checks all 45 counts against that table.

```sh
python prepare_inputs.py admissions.csv.gz session_case_map.json paired_changes.csv regenerated
```

This subset starts at recorded queue admissions. Replaying score ranking, checking record-budget decisions or counting negative admissions requires the original queue inputs. Upstream AIT datasets and labels retain the terms stated by their publishers. [AIT-LDS v2.0](https://zenodo.org/records/5789064) · [AIT-ADS](https://zenodo.org/records/8263181)

AIT Alert Data Set attribution: Max Landauer, Florian Skopik and Markus Wurzenberger (Zenodo, 2023), [DOI 10.5281/zenodo.8263181](https://doi.org/10.5281/zenodo.8263181), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The supplied tables group study sessions, replace original identifiers with local aliases, and project official event tags into scene steps and cases.
