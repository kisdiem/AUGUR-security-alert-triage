"""Export score-only audit data from archived cross-source experiments (requires NumPy)."""

import argparse
import csv
import io
import json
from collections import defaultdict
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import numpy as np


SEEDS = (42, 123, 2024, 3407, 31415)
ARMS = ("cats", "tree5", "tree17")


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def add_csv(archive, filename, header, records):
    buf = io.StringIO(newline="")
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(records)
    info = ZipInfo(filename, (1980, 1, 1, 0, 0, 0))
    archive.writestr(info, buf.getvalue().encode("ascii"), compress_type=ZIP_DEFLATED)


def export(membership_file, alert, data_manifest, out):
    members = defaultdict(list)
    for r in read(membership_file):
        members[r["stream"]].append((int(r["ordinal"]), r["sid"]))
    references = defaultdict(list)
    for r in read(alert / "session_scores.csv"):
        references[r["stream"]].append(r)
    if members.keys() != references.keys():
        raise ValueError("Sensor streams disagree between scores and membership")

    manifest = json.loads(data_manifest.read_text(encoding="utf-8"))
    receipt = {k: manifest[k] for k in ("upstream", "commit")}
    receipt["streams"] = [{k: s[k] for k in ("stream", "source", "file", "sha256", "observed", "known")}
                          for s in manifest["streams"]]
    receipt["folds"] = {}
    for source in sorted({s["source"] for s in receipt["streams"]}):
        fit = json.loads((alert / f"{source}_fit.json").read_text(encoding="utf-8"))
        receipt["folds"][source] = {
            "train_streams": fit["training_streams"], "test_streams": fit["test_streams"],
            "windows_seconds": fit["cats_training"]["windows_seconds"],
            "cats_weights": fit["cats_training"]["weights"]
        }
    (out / "source_manifest.json").write_text(json.dumps(receipt, indent=2) + "\n", encoding="utf-8")

    with ZipFile(out / "score_inputs.zip", "w") as z:
        for stream, membership in sorted(members.items()):
            ordered = sorted(membership)
            if [i for i, _ in ordered] != list(range(len(ordered))):
                raise ValueError("Alert ordinals must cover their sensor exactly once")
            # Local integer keys retain the archive's session tie order without its identifiers.
            ids = {sid: i for i, sid in enumerate(sorted({sid for _, sid in ordered}), 1)}
            columns = ["cats"] + [f"{arm}__{seed}" for arm in ARMS[1:] for seed in SEEDS]
            scores = []
            for column in columns:
                with np.load(alert / "scores" / f"{stream}__{column}.npz", allow_pickle=False) as a:
                    if a["score"].shape != (len(ordered),):
                        raise ValueError(f"Score array shape mismatch in {stream}/{column}")
                    scores.append(a["score"].tolist())
            # The maximum is invariant to row order. The file omits original ordering and times.
            alerts = sorted((ids[sid], *(col[i] for col in scores)) for i, sid in ordered)
            add_csv(z, f"{stream}/alerts.csv", ["session", *columns], alerts)
            fields = [name for arm in ARMS for name in (arm, arm + "_selected5")]
            rows = sorted((ids[r["sid"]], int(r["seed"]), int(r["y"]), int(r["rows"]),
                           *(r[k] for k in fields)) for r in references[stream])
            add_csv(z, f"{stream}/sessions.csv", ["session", "seed", "positive", "cost", *fields], rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("membership_csv", "alert_result_directory", "upstream_manifest_json", "output_directory"):
        p.add_argument(arg, type=Path)
    opts = p.parse_args()
    opts.output_directory.mkdir(exist_ok=True, parents=True)
    export(opts.membership_csv, opts.alert_result_directory, opts.upstream_manifest_json, opts.output_directory)
