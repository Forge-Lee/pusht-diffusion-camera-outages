"""Reconstruct paired success, completion times and cross-seed counts from generated CSVs."""
import argparse
import csv
from collections import Counter
from pathlib import Path
from statistics import median


def read(path):
    pairs = {}
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            arm, seed = row["model"], int(row["env_seed"])
            key = row["success"].lower()
            if (key not in {"true", "false"} or arm not in {"B", "C"} or
                row["condition"] != "fixed60" or arm in pairs.setdefault(seed, {})):
                raise ValueError(f"Inconsistent episode {seed}/{arm} in {path}")
            pairs[seed][arm] = (key == "true", int(row["steps"]))
    if set(pairs) != set(range(2000, 2050)) or any(set(r) != {"B", "C"} for r in pairs.values()):
        raise ValueError(f"Expected 50 complete matched starts in {path}")
    return pairs


def summarize(root):
    outcomes = []
    for train in (3002, 3003):
        pairs = read(root/str(train)/"per_episode.csv")
        counts = {arm: sum(r[arm][0] for r in pairs.values()) for arm in ("B", "C")}
        state = {s: int(r["C"][0])-int(r["B"][0]) for s, r in pairs.items()}
        steps = [r["C"][1]-r["B"][1] for r in pairs.values() if r["C"][0] and r["B"][0]]
        print(f"{train}: B={counts['B']}/50 C={counts['C']}/50, C-B={sum(state.values())*2:+d} pp; "
              f"shared successes={len(steps)}, median C-B steps={median(steps) if steps else 'n/a'}")
        outcomes.append(state)
    x, y = outcomes
    cells = Counter((x[s], y[s]) for s in x)
    print("Rows = 3002; columns = 3003. Both axes: B only, tie, C only.")
    for i in (-1, 0, 1):
        print(*(cells[i, j] for j in (-1, 0, 1)), sep="\t")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("result_dir", type=Path)
    summarize(p.parse_args().result_dir)
