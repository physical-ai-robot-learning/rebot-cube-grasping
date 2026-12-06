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
    # Compare equal-sized ends of the y axis at each of the 20 logged x levels.
    x_levels = sorted({float(row["case_x"]) for row in grid})
    y_levels = sorted({float(row["case_y"]) for row in grid})
    assert len(x_levels) == len(y_levels) == 20
    assert len({(row["case_x"], row["case_y"]) for row in grid}) == len(grid) == 400
    differences = []
    for x in x_levels:
        at_x = [row for row in grid if float(row["case_x"]) == x]
        counts = [
            sum(int(row["rsr_old"]) for row in at_x if float(row["case_y"]) in band)
            for band in (y_levels[:5], y_levels[-5:])
        ]
        differences.append(counts[0] - counts[1])
    print(f"Low-y band led high-y band at {sum(d > 0 for d in differences)}/{len(x_levels)} x levels")
    print(f"Extra geometric reaches per five placements: {min(differences)} to {max(differences)}")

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
