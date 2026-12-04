"""Optional export from the original queue archive and verification against its paired totals."""

import argparse
import csv
import gzip
import json
from pathlib import Path

from reproduce import ARMS, calculate


def write_rows(path, header, rows):
    with path.open("w", encoding="utf-8", newline="") as target:
        writer = csv.writer(target, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("admissions", type=Path, help="archived admissions.csv.gz")
    parser.add_argument("case_map", type=Path, help="archived session_case_map.json")
    parser.add_argument("paired", type=Path, help="archived paired_changes.csv")
    parser.add_argument("out", type=Path, help="new or empty output directory")
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error("output directory must be empty")

    with args.case_map.open(encoding="utf-8") as source:
        crosswalk = {row["id"]: row for row in json.load(source)}
    admissions = []
    with gzip.open(args.admissions, "rt", encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            arm, session = row["arm"], row["id"]
            if row["rotation"] == "422" and row["y"] == "1" and arm in ARMS:
                if row["scene"] != crosswalk[session]["scene"]:
                    raise ValueError(f"Scene mismatch for {session}")
                admissions.append((int(row["seed"]), int(row["fold"]), arm, session))
    if len(admissions) != len(set(admissions)):
        raise ValueError("Duplicate admission within one seed, fold and arm")

    session_ids = sorted({row[3] for row in admissions})
    scene_ids = sorted({crosswalk[s]["scene"] for s in session_ids})
    sessions = {s: f"S{i:03}" for i, s in enumerate(session_ids, 1)}
    scenes = {s: f"N{i}" for i, s in enumerate(scene_ids, 1)}
    args.out.mkdir(parents=True, exist_ok=True)
    write_rows(args.out / "admissions.csv", ("seed", "fold", "arm", "session"),
               ((seed, fold, arm, sessions[s]) for seed, fold, arm, s in sorted(admissions)))

    label_rows = []
    for session in session_ids:
        row = crosswalk[session]
        scene = row["scene"]
        cases = sorted(c.split(":") for c in row["cases"])
        if not cases or any(prefix != scene or case not in ("A", "B") for prefix, case in cases):
            raise ValueError(f"Invalid case key for {session}")
        tags = sorted(row["event_tags"])
        if not tags:
            raise ValueError(f"Missing event tags for {session}")
        label_rows.append((sessions[session], scenes[scene], "|".join(tags),
                           "|".join(case for _, case in cases)))
    write_rows(args.out / "session_labels.csv", ("session", "scene", "steps", "cases"), label_rows)

    with args.paired.open(encoding="utf-8", newline="") as source:
        expected = [row for row in csv.DictReader(source) if row["rotation"] == "422"
                    and row["fold"] == "0" and row["comparator"] == "host_reference"]
    result = list(calculate(args.out))
    expected = sorted(expected, key=lambda row: int(row["seed"]))
    if result != [{key: int(row[key]) for key in result[0]} for row in expected]:
        raise ValueError("Computed counts differ from the original paired_changes.csv")


if __name__ == "__main__":
    main()
