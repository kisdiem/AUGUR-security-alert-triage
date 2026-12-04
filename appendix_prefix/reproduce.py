"""Recompute the selected Appendix A.1 evidence from derived ranks and readouts."""

import csv
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path


DATA = Path(__file__).resolve().parent / "data"
ARMS = ("current", "host_reference", "augur")
SEEDS = {42, 1337, 2025, 31415, 8675309}


def rows(filename):
    with (DATA / filename).open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def single_alerts():
    census = rows("census.csv")
    members = {r["session"]: r for r in rows("members.csv")}
    groups = {r["group"] for r in census if int(r["positive"]) and int(r["negative"])}
    observed_sizes = Counter((r["group"], int(r["positive"])) for r in members.values())
    for r in census:
        group = r["group"]
        if group in groups and (observed_sizes[group, 1], observed_sizes[group, 0]) != (
                int(r["positive"]), int(r["negative"])):
            raise ValueError("The matched roster differs from the single-alert census")
    cells = defaultdict(list)
    frequency, hits = Counter(), Counter()
    appearances = set()
    for r in rows("ranks.csv"):
        session = r["session"]
        m = members[session]
        appearance = session, r["fold"], r["seed"]
        if appearance in appearances or int(r["seed"]) not in SEEDS:
            raise ValueError("Invalid or duplicate held-out appearance")
        appearances.add(appearance)
        frequency[session] += 1
        cells[r["fold"], r["seed"], m["group"]].append(r)
        if m["positive"] == "1":
            for arm in ARMS:
                hits[arm] += int(r[arm + "_neg_ge"]) <= int(r["negative_budget"])
    if set(frequency) != set(members) or set(frequency.values()) != {10}:
        raise ValueError("Expected ten held-out appearances for each matched session")
    pair_scores = defaultdict(Counter)
    for (_, _, group), cell in cells.items():
        sides = [[r for r in cell if members[r["session"]]["positive"] == y] for y in ("1", "0")]
        for positive in sides[0]:
            for negative in sides[1]:
                pair_scores[group]["pairs"] += 1
                for arm in ARMS:
                    p, n = (int(row[arm + "_rank"]) for row in (positive, negative))
                    pair_scores[group][arm] += 2 * (p < n) + (p == n)
    order_pct = {arm: round(100 * float(sum(Fraction(x[arm], 2 * x["pairs"])
                 for x in pair_scores.values()) / len(groups)), 2) for arm in ARMS}
    delta = [x["host_reference"] - x["current"] for x in pair_scores.values()]
    prior = Counter(int(r["positive"]) for r in members.values() if r["prior_close_seconds"]
                    and float(r["prior_close_seconds"]) <= 36 * 3600)
    return dict(sessions=sum(int(r["positive"]) + int(r["negative"]) for r in census),
                positives=sum(int(r["positive"]) for r in census), mixed_groups=len(groups),
                mixed_negatives=sum(r["positive"] == "0" for r in members.values()),
                positive_appearances=sum(frequency[s] for s, r in members.items() if r["positive"] == "1"),
                ordering_percent=order_pct, improved_declined_tied=[sum(v > 0 for v in delta),
                sum(v < 0 for v in delta), delta.count(0)], retrospective_hits=dict(hits),
                prior_within_36h_positive_negative=[prior[1], prior[0]])


def harrison():
    trace = json.loads((DATA / "harrison.json").read_bytes())
    queues = trace["queues"]
    extra = [q for q in queues if q["full"] and not q["context"]]
    return dict(prior_host=trace["prior_same_host"], prior_other_sessions=trace["prior_other_sessions"],
                recent_in_current=sum(trace["recent_same_session"]), recent_events=len(trace["recent_same_session"]),
                hits=[sum(q[k] for q in queues) for k in ("context", "one_hour", "day", "full")],
                removed_by_zeroing=sum(q["empty_on_addition"] == 0 for q in extra))


def wilson():
    details = json.loads((DATA / "wilson_readouts.json").read_bytes())
    frozen = rows("wilson_frozen.csv")
    windows = rows("wilson_windows.csv")
    output = {}
    for session, data in details.items():
        cells = [r for r in frozen if r["session"] == session]
        if len({(r["fold"], r["seed"]) for r in cells}) != 10 or len(cells) != 20:
            raise ValueError("Expected ten paired Wilson cutoffs")
        result = dict(positive=data["positive"], query_label_length=data["query_label_length"],
                      filename_marker=data["filename_marker"], frozen_current_host=[
                      sum(int(r["admitted"]) for r in cells if r["arm"] == arm) for arm in ARMS[:2]])
        if data["positive"]:
            hits = Counter()
            selected = [r for r in windows if r["session"] == session]
            expected_cells = {(kind, arm, seed) for kind, arms in (
                ("normalized", ("age_h12", "age_h24", "full")),
                ("original", ("current", "all_h1", "all_h12", "all_h24", "full")))
                for arm in arms for seed in SEEDS}
            if len(selected) != len(expected_cells) or {
                (r["expression"], r["arm"], int(r["seed"])) for r in selected
            } != expected_cells:
                raise ValueError("Missing or duplicate Wilson window cells")
            for r in selected:
                hits[r["expression"], r["arm"]] += int(r["neg_ge"]) <= int(r["negative_budget"])
            result.update(prior_signature_seconds=data["preceding_signature_seconds"],
                          max_first_age_hours=round(math.expm1(10 * data["first_age_scaled"]) / 3600, 2),
                          differing_channels_24h_36h=[len(data["channels_differing_from_full"][key])
                                                      for key in ("age_h24", "age_h36")],
                          normalized_hits_12h_24h_full=[hits["normalized", arm] for arm in ("age_h12", "age_h24", "full")],
                          original_hits=[hits["original", arm] for arm in ("current", "all_h1", "all_h12", "all_h24", "full")])
        output[session] = result
    return output


if __name__ == "__main__":
    result = dict(harrison=harrison(), single_alerts=single_alerts(), wilson=wilson())
    expected = json.loads((DATA.parent / "expected.json").read_bytes())
    if result != expected:
        raise SystemExit("A.1 differs from expected.json:\n" + json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
