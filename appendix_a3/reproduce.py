"""Print Appendix A.3 coverage differences from the positive queue admissions."""

import csv
import sys
from collections import defaultdict
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"
SEEDS = (42, 1337, 2025, 31415, 8675309)
ARMS = ("augur", "host_reference")


def coverage(sessions, labels):
    steps = set()
    cases = set()
    for session in sessions:
        scene, tags, case_labels = labels[session]
        steps.update((scene, tag) for tag in tags)
        cases.update((scene, case) for case in case_labels)
    return sessions, steps, cases


def calculate(directory):
    labels = {}
    with (directory / "session_labels.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            session = row["session"]
            if session in labels:
                raise ValueError(f"Duplicate session in label map: {session}")
            labels[session] = (row["scene"], row["steps"].split("|"), row["cases"].split("|"))

    # A session can be admitted in two folds. Count it once per seed and arm.
    selected = defaultdict(set)
    folds = defaultdict(set)
    with (directory / "admissions.csv").open(encoding="utf-8", newline="") as source:
        for row in csv.DictReader(source):
            key = int(row["seed"]), row["arm"]
            selected[key].add(row["session"])
            folds[key].add(int(row["fold"]))
    expected_keys = {(seed, arm) for seed in SEEDS for arm in ARMS}
    if set(selected) != expected_keys or any(v != set(range(1, 9)) for v in folds.values()):
        raise ValueError("Expected positive admissions for every seed, arm and fold")
    if set().union(*selected.values()) != set(labels):
        raise ValueError("Admitted session keys and label keys do not match")

    for seed in SEEDS:
        augur = coverage(selected[seed, "augur"], labels)
        reference = coverage(selected[seed, "host_reference"], labels)
        counts = {"seed": seed}
        for name, full, host in zip(("sessions", "scene_steps", "scene_cases"), augur, reference):
            counts[name + "_gain"] = len(full - host)
            counts[name + "_loss"] = len(host - full)
            counts[name + "_shared"] = len(full & host)
        yield counts


if __name__ == "__main__":
    rows = list(calculate(DATA))
    with (DATA.parent / "expected.csv").open(encoding="utf-8", newline="") as source:
        expected = [{key: int(value) for key, value in row.items()} for row in csv.DictReader(source)]
    if rows != expected:
        sys.exit("Computed coverage differs from expected.csv (archived paired counts)")
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
