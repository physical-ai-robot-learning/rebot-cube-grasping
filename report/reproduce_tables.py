"""Recount stages, placement weights, and the spatial bands from the S4 episode files."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import mean

RESULTS = Path(__file__).resolve().parents[1] / "results" / "project2" / "reeval"


def episodes(protocol):
    with (RESULTS / protocol / "episodes.csv").open(newline="") as stream:
        return list(csv.DictReader(stream))


def main():
    for protocol in ("bench86", "grid400", "staged_e2e"):
        rows = episodes(protocol)
        handovers = sum(int(row["search"]) for row in rows)
        triggers = sum(int(row["rsr"]) for row in rows)
        print(protocol, "episodes:", len(rows), "handovers:", handovers, "sensor triggers:", triggers)
        if protocol == "staged_e2e":
            continue  # geometric reach was unmeasured under this protocol
        by_case = defaultdict(list)
        for row in rows:
            by_case[row["case"]].append(int(row["rsr_old"]))
        reached = sum(map(sum, by_case.values()))
        print(" geometric reach per episode:", reached / len(rows),
              "per placement:", mean(mean(visits) for visits in by_case.values()),
              "per handover:", reached / handovers)
        if protocol == "bench86":
            print("visits per placement, placements, episodes, geometric reaches")
            for count in sorted({len(visits) for visits in by_case.values()}):
                cases = [visits for visits in by_case.values() if len(visits) == count]
                print(count, len(cases), count * len(cases), sum(map(sum, cases)))
    grid = episodes("grid400")
    for coordinate in ("case_x", "case_y"):
        levels = sorted({float(row[coordinate]) for row in grid})
        assert len(levels) == 20
        print(coordinate, "bands: low, high, episodes, search, geometric reach")
        for i in range(0, len(levels), 5):
            band = levels[i:i+5]
            selected = [row for row in grid if float(row[coordinate]) in band]
            print(band[0], band[-1], len(selected), sum(int(row["search"]) for row in selected),
                  sum(int(row["rsr_old"]) for row in selected))


if __name__ == "__main__":
    main()
