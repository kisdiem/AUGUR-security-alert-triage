"""Rebuild the two Vista shift queues from sealed scores, before consulting labels."""

import math
from collections import defaultdict
from pathlib import Path

from prepare_inputs import read_csv, session_keys, write_csv


DATA = Path(__file__).resolve().parent / "data"
SHIFT_NS = 8 * 3600 * 10**9
DELAY_NS = 300 * 10**9
ARMS = ("current", "host", "full")


def project(replay_root, dest):
    metadata = read_csv(replay_root / "cic_readouts/sessions.csv")
    scores = {r["sid"]: r for r in read_csv(replay_root / "cic_predictions/scores.csv")}
    if len(metadata) != len(scores) or {r["sid"] for r in metadata} != set(scores):
        raise ValueError("Session membership differs from the frozen score release")
    known = {r["sid"] for name in ("reviewed_sessions.csv", "positive_session_ranks.csv")
             for r in read_csv(replay_root / "replay" / name)}
    aliases = session_keys(known, "s")
    aliases.update(session_keys(set(scores) - known, "u"))
    origin = min(int(r["last_ns"]) for r in metadata) // SHIFT_NS * SHIFT_NS
    rows = []
    for tie_order, record in enumerate(sorted(metadata, key=lambda r: r["sid"])):
        sid = record["sid"]
        rows.append({"session": aliases[sid], "tie_order": tie_order,
                     "end_ns_from_shift_start": int(record["last_ns"]) - origin,
                     "alert_cost": record["rows"], **{arm: scores[sid][arm] for arm in ARMS}})
    write_csv(dest, rows[0].keys(), rows)


def verify():
    rows = read_csv(DATA / "vista_candidates.csv")
    if len(rows) != 55 or len({r["session"] for r in rows}) != 55:
        raise ValueError("Expected 55 distinct candidate sessions")
    if {int(r["tie_order"]) for r in rows} != set(range(len(rows))):
        raise ValueError("Invalid stable tie order")
    cutoff = max(int(r["end_ns_from_shift_start"]) for r in rows)
    eligible = defaultdict(list)
    for row in rows:
        if any(not math.isfinite(float(row[arm])) for arm in ARMS):
            raise ValueError("Nonfinite candidate score")
        release = int(row["end_ns_from_shift_start"]) + DELAY_NS
        if release <= cutoff:
            eligible[release // SHIFT_NS + 1].append(row)
    if {k: len(v) for k, v in eligible.items()} != {1: 23, 2: 30}:
        raise ValueError("Eligible candidates differ from the frozen dispatch")
    ledger = {(r["scorer"], int(r["shift"]), int(r["rank"])): r["session"]
              for r in read_csv(DATA / "vista_reviews.csv")}
    decided = {}
    cost = defaultdict(int)
    for shift, candidates in eligible.items():
        for arm in ARMS:
            ranked = sorted(candidates, key=lambda r: (-float(r[arm]), int(r["tie_order"])))
            for rank, row in enumerate(ranked[:10], 1):
                decided[arm, shift, rank] = row["session"]
                cost[arm] += int(row["alert_cost"])
    if decided != ledger or any(cost[arm] != 23883 for arm in ARMS):
        raise ValueError("A reconstructed rank, admission or record cost differs from the sealed queues")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, metavar="ARCHIVED_REPLAY_ROOT")
    parser.add_argument("--output", type=Path, default=DATA / "vista_candidates.csv")
    args = parser.parse_args()
    if args.project:
        project(args.project, args.output)
    else:
        verify()
        print("55 candidates; 23 and 30 eligible; all 60 memberships and ranks match; 23,883 alerts per scorer")
