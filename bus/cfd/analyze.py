"""
Results of the NASA test-van validation, against the criteria fixed in
README.md before any run:
  1. the computed drag reduction from A (square) to B (rounded vertical
     corners) lies within 30-50% (NASA: 40%);
  2. it changes by less than 5 percentage points between the two finest meshes.

Cd is averaged over the last N_AVG iterations; its standard deviation over
that window measures the unsteadiness a steady solver leaves.

    python bus/cfd/analyze.py
"""

import glob
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(HERE, "runs")
N_AVG = 500
NASA = {"A_square": 1.13, "B_rounded": 0.68}            # NASA TP-1999-206574, Table 1
NASA_CUT = (NASA["A_square"] - NASA["B_rounded"]) / NASA["A_square"] * 100
LEVELS = ["coarse", "medium", "fine"]


def read_cd(case):
    f = glob.glob(os.path.join(case, "postProcessing", "forceCoeffs1", "*", "coefficient.dat"))
    if not f:
        return None
    rows, cols = [], None
    for line in open(sorted(f)[-1]):
        if line.startswith("#"):
            h = line[1:].split()
            if "Cd" in h:
                cols = h
            continue
        if line.strip():
            rows.append([float(v) for v in line.split()])
    a = np.array(rows)
    cd = a[:, cols.index("Cd")]
    tail = cd[-N_AVG:]
    return dict(iterations=int(a[-1, 0]), cd=float(tail.mean()), cd_sd=float(tail.std(ddof=1)),
                cd_history=cd)


def main():
    res = {}
    for case in sorted(glob.glob(os.path.join(RUNS, "nasa_*"))):
        name = os.path.basename(case)[len("nasa_"):]
        config, level = name.rsplit("_", 1)
        r = read_cd(case)
        if r:
            res.setdefault(level, {})[config] = r
    lines = [f"NASA test van, aerodynamic Cd on the 35.3 ft^2 box cross-section "
             f"(mean and SD over the last {N_AVG} iterations)", ""]
    cuts = {}
    for level in LEVELS:
        if level not in res:
            continue
        for config in ("A_square", "B_rounded"):
            if config in res[level]:
                r = res[level][config]
                lines.append(f"  {level:6s} {config:9s} Cd {r['cd']:.4f} +/- {r['cd_sd']:.4f} "
                             f"({r['iterations']} iterations; NASA {NASA[config]})")
        if len(res[level]) == 2:
            a, b = res[level]["A_square"]["cd"], res[level]["B_rounded"]["cd"]
            cuts[level] = (a - b) / a * 100
            lines.append(f"  {level:6s} drag reduction A -> B: {cuts[level]:.1f}% (NASA {NASA_CUT:.1f}%)")
        lines.append("")
    if cuts:
        finest = [lv for lv in LEVELS if lv in cuts][-2:]
        lines.append("Criterion 1 (reduction within 30-50%): "
                     + ", ".join(f"{lv} {'PASS' if 30 <= cuts[lv] <= 50 else 'FAIL'}" for lv in cuts))
        if len(finest) == 2:
            d = abs(cuts[finest[1]] - cuts[finest[0]])
            lines.append(f"Criterion 2 (change between {finest[0]} and {finest[1]} < 5 points): "
                         f"{d:.1f} points, {'PASS' if d < 5 else 'FAIL'}")
        else:
            lines.append("Criterion 2: needs two mesh levels with both configurations")
    out = "\n".join(lines)
    print(out)
    with open(os.path.join(HERE, "results_nasa_van.txt"), "w") as fh:
        fh.write(out + "\n")
    with open(os.path.join(HERE, "results_nasa_van.json"), "w") as fh:
        json.dump({lv: {c: {k: v for k, v in r.items() if k != "cd_history"}
                        for c, r in d.items()} for lv, d in res.items()}, fh, indent=1)


if __name__ == "__main__":
    main()
