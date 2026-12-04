"""Check whether each recorded first case review occurs in the first affordable shift."""

import csv
import json
from collections import Counter, defaultdict
from pathlib import Path


HERE = Path(__file__).resolve().parent
ARMS = ("current", "host_reference", "augur")


def rows(name):
    with (HERE / "data" / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def first_opportunities():
    tagged = defaultdict(list)
    for row in rows("eligible.csv"):
        allowance = int(row["records"]) // 20
        for family in ("A", "B"):
            costs = row["costs_" + family]
            if costs:
                minimum = min(int(n) for n in costs.split("|"))
                tagged[row["scene"], family].append((int(row["shift"]), allowance, minimum))
    feasible, delayed = {}, {}
    for key, entries in tagged.items():
        earliest, cap, cost = min(entries)
        feasible[key] = min(s for s, budget, needed in entries if needed <= budget)
        if feasible[key] != earliest:
            delayed["/".join(key)] = dict(cheapest_records=cost, allowance=cap,
                                          waiting_shifts=feasible[key] - earliest)
    return feasible, delayed


def check():
    feasible, delayed = first_opportunities()
    seen = set()
    exposures, matches = Counter(), defaultdict(Counter)
    for row in rows("first_reviews.csv"):
        rotation, fold, seed = row["rotation"], int(row["fold"]), int(row["seed"])
        key = row["scene"], row["family"]
        appearance = rotation, fold, seed, key
        if appearance in seen or not 1 <= fold <= 8:
            raise ValueError("Duplicate appearance or invalid fold")
        seen.add(appearance)
        exposures[rotation, seed, key] += 1
        for arm in ARMS:
            if row[arm] and int(row[arm]) == feasible[key]:
                matches[rotation][arm] += 1
    seeds = (42, 1337, 2025, 31415, 8675309)
    expected_exposures = {(rot, seed, key): count for rot, count in (("611", 1), ("422", 2))
                          for seed in seeds for key in feasible}
    if exposures != expected_exposures:
        raise ValueError("Case exposure counts differ across folds or seeds")
    return dict(cases=len(feasible), affordable_on_first_evidence=len(feasible) - len(delayed),
                delayed=delayed, first_feasible_matches=dict(matches))


if __name__ == "__main__":
    result = check()
    if result != json.loads((HERE / "expected.json").read_bytes()):
        raise SystemExit("Shift results differ from the archived reference:\n" + json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
