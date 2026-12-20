"""Join two archived simulations by starting condition, never by row order."""
import csv
from collections import defaultdict
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "results/project2/reeval"


def read(protocol):
    with (ROOT / protocol / "episodes.csv").open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def key(row):
    return (int(row["case"]), int(row["seed"]),
            *(Decimal(row[k]) for k in ("case_x", "case_y", "case_yaw", "case_wrist_start")))


def grouped(bench, extended):
    visits, later = defaultdict(list), {}
    for row in bench:
        flag = int(row["rsr_old"])
        if flag not in (0, 1):
            raise ValueError("Invalid geometric reach indicator")
        visits[key(row)].append(flag)
    for row in extended:
        k = key(row)
        if k in later or any(row[s] not in {"0", "1"} for s in ("search", "rsr", "lift")):
            raise ValueError(f"Duplicate case or invalid flag at {k}")
        later[k] = row
    if not visits or visits.keys() != later.keys():
        raise ValueError("The two starting-condition sets differ")
    groups = defaultdict(list)
    for k, flags in visits.items():
        label = "all" if all(flags) else "some" if any(flags) else "none"
        groups[label].append((flags, later[k]))
    return groups


def main():
    groups = grouped(read("bench86"), read("staged_e2e"))
    print("Bench reach group | cases | bench visits | reaches | extended handovers | triggers | lifts")
    for label in ("all", "some", "none"):
        rows = groups[label]
        print(label, len(rows), sum(len(v) for v, _ in rows), sum(sum(v) for v, _ in rows),
              *(sum(int(r[k]) for _, r in rows) for k in ("search", "rsr", "lift")), sep=" | ")
    print("Geometric reach is scored only in bench86. Repeated visits have unequal counts.")


if __name__ == "__main__":
    main()
