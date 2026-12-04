"""Optional projection of the original research archives. Requires NumPy."""

import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZipFile

import numpy as np


ARMS = ("current", "host_reference", "augur")
FOCAL = ("wilson_000376", "wilson_000382")
WILSON = FOCAL + ("wilson_000038", "wilson_000363")
SEEDS = (42, 1337, 2025, 31415, 8675309)


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def save_rows(target, records):
    with target.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, list(records[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def roster(trace, out):
    singles = rows(trace)
    groups = defaultdict(list)
    for row in singles:
        groups[row["scene"], row["signature"]].append(row)
    census, mixed = [], {}
    for index, (key, group) in enumerate(sorted(groups.items()), 1):
        alias = f"G{index:03}"
        pos = sum(r["y"] == "1" for r in group)
        census.append(dict(group=alias, positive=pos, negative=len(group) - pos))
        if 0 < pos < len(group):
            for r in group:
                mixed[r["id"]] = dict(scene=key[0], group=alias, y=int(r["y"]),
                                      prior=r["last_prior_same_signature_age_lower_bound_sec"])
    for index, sid in enumerate(sorted(mixed), 1):
        mixed[sid]["session"] = sid if sid in WILSON else f"S{index:03}"
    save_rows(out / "census.csv", census)
    save_rows(out / "members.csv", [dict(session=r["session"], group=r["group"],
              positive=r["y"], prior_close_seconds=r["prior"]) for r in mixed.values()])
    return mixed


def order_rows(scores, mixed, out):
    orders, decisions = [], []
    with ZipFile(scores) as archive:
        for name in sorted(archive.namelist()):
            if not (Path(name).name.startswith("422_") and name.endswith(".test.npz")):
                continue
            _, _, fold, seed = Path(name).name.split(".")[0].split("_")
            cutoffs = json.loads(archive.read(name.replace(".test.npz", ".cutoffs.json")))
            with np.load(io.BytesIO(archive.read(name)), allow_pickle=False) as packed:
                data = {key: packed[key] for key in packed.files}
                by_scene = defaultdict(list)
                for i, sid in enumerate(data["ids"].astype(str)):
                    by_scene[sid.rsplit("_", 1)[0]].append(i)
                for scene, indices in by_scene.items():
                    negatives = [i for i in indices if data["y"][i] == 0]
                    # Full-scene dense rank preserves exact ties. A smaller rank corresponds to a higher score.
                    ranks = {arm: {score: rank for rank, score in enumerate(
                        sorted(set(data[arm][indices]), reverse=True), 1)} for arm in ARMS}
                    for i in indices:
                        sid = str(data["ids"][i])
                        if sid not in mixed:
                            continue
                        member = mixed[sid]
                        if member["y"] != data["y"][i] or member["scene"] != scene:
                            raise ValueError("Session metadata differs between archives")
                        row = dict(fold=int(fold), seed=int(seed), session=member["session"],
                                   negative_budget=len(negatives) // 100)
                        for arm in ARMS:
                            score = data[arm][i]
                            row[arm + "_rank"] = ranks[arm][score]
                            row[arm + "_neg_ge"] = int(np.sum(data[arm][negatives] >= score))
                            if sid in WILSON and arm != "augur":
                                decisions.append(dict(fold=int(fold), seed=int(seed), session=sid, arm=arm,
                                                      admitted=int(score >= cutoffs[arm])))
                        orders.append(row)
    save_rows(out / "ranks.csv", orders)
    save_rows(out / "wilson_frozen.csv", decisions)


def write_harrison(directory, out):
    def selected(file):
        return [r for r in rows(directory / file) if r["session_id"] == "harrison_001195"]

    cases = json.loads((directory / "deepcase_multiple_case_traces__traces.json").read_bytes())["cases"]
    event = next(c["representative_event"] for c in cases if c["session_id"] == "harrison_001195")
    empty = {r["seed"]: int(r["remains"]) for r in selected("deepcase_fixed_history__per_case.csv")
             if r["view"] == "empty"}
    counts = []
    for r in selected("deepcase_action_window_analysis__positive_cases.csv"):
        counts.append(dict(seed=int(r["seed"]), context=int(r["context_hit"]),
                           one_hour=int(r["window1h_hit"]), day=int(r["window24h_hit"]),
                           full=int(r["host_actions_hit"]), empty_on_addition=empty.get(r["seed"])))
    result = dict(prior_same_host=event["prior_same_host"], prior_other_sessions=event["prior_other_sessions"],
                  recent_same_session=[r["same_session"] for r in event["context"]], queues=counts)
    (out / "harrison.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def write_wilson(study, original, evidence, out):
    audit = json.loads(evidence.read_bytes())
    details = {}
    for sid in WILSON:
        entry = audit["whole_cohort"][sid]
        details[sid] = dict(positive=entry["policy"], query_label_length=entry["dns"]["label_length"],
                            filename_marker=entry["dns"]["file_marker"])
    for sid in FOCAL:
        trace = audit["cases"][sid]
        ages = [r["seconds_before"] for r in trace["prior_24h_latest_200"]["examples"]
                if r["signature"] in trace["signature_set"]]
        details[sid]["preceding_signature_seconds"] = min(ages)
    paths = [(study / "robustness/run_01/fold_08/test_predictions.npz", "normalized", seed)
             for seed in SEEDS]
    paths.extend((original / f"611_fold_08_{seed}.test.npz", "original", seed) for seed in SEEDS)
    ranks = []
    for path, kind, seed in paths:
        with np.load(path, allow_pickle=False) as data:
            for sid in FOCAL:
                i = list(data["ids"]).index(sid)
                arms = ("age_h12", "age_h24", "full") if kind == "normalized" else (
                    "current", "all_h1", "all_h12", "all_h24", "full")
                for arm in arms:
                    scores = data[f"{arm}__{seed}" if kind == "normalized" else arm]
                    neg = scores[data["y"] == 0]
                    ranks.append(dict(session=sid, expression=kind, arm=arm, seed=seed,
                                      negative_budget=len(neg) // 100, neg_ge=int(np.sum(neg >= scores[i]))))
    with np.load(study / "features/wilson/readouts.npz", allow_pickle=False) as data:
        for sid in FOCAL:
            i = list(data["ids"]).index(sid)
            full = data["full"][i]
            details[sid]["first_age_scaled"] = float(full[6])
            details[sid]["readout_channels"] = len(full)
            details[sid]["channels_differing_from_full"] = {
                arm: np.flatnonzero(data[arm][i] != full).tolist() for arm in ("age_h24", "age_h36")}
    (out / "wilson_readouts.json").write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
    save_rows(out / "wilson_windows.csv", ranks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("matched_controls_zip", "singleton_prior_csv", "source_evidence_json",
                "deepcase_analysis_dir", "retention_v2_dir", "original_611_refit_dir", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    if any(args.output.iterdir()):
        parser.error("output must be empty")
    mixed = roster(args.singleton_prior_csv, args.output)
    order_rows(args.matched_controls_zip, mixed, args.output)
    write_harrison(args.deepcase_analysis_dir, args.output)
    write_wilson(args.retention_v2_dir, args.original_611_refit_dir, args.source_evidence_json, args.output)
