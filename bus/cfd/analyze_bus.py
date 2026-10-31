"""
Results of the bus front-rounding sweep, as fixed in README.md (step 2).

    python bus/cfd/analyze_bus.py                  # today's radius 0.15 m (photo estimate)
    python bus/cfd/analyze_bus.py --today 0.12     # once the radius is measured

Cd is the mean over the last 500 iterations (analyze.read_cd). The cut from
today's radius r1 to a fairing radius r2 is (Cd(r1) - Cd(r2)) / Cd(r1). Cd at
a radius between computed ones is interpolated linearly.
"""

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from analyze import read_cd                                         # noqa: E402

MESH_U = 2.8                  # points: the van's fine-mesh GCI (step 1)
BIAS = (1.5, 3.7)             # points: possible overstatement found on the van


def collect():
    res = {}
    for case in glob.glob(os.path.join(HERE, "runs", "bus_r*_skirt*_*")):
        m = re.search(r"bus_r(\d+)_skirt(\d+)_(\w+)$", case)
        r = read_cd(case)
        if m and r and r["iterations"] >= 1500:
            res.setdefault((int(m[2]), m[3]), {})[int(m[1]) / 100] = r
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--today", type=float, default=0.15)
    a = ap.parse_args()
    res = collect()
    lines = ["KSRTC Ashwamedha Classic, front-rounding sweep at 75 km/h "
             "(Cd on W x (H - skirt), mean and SD over the last 500 iterations)", ""]
    out = {}
    for (skirt, level), d in sorted(res.items()):
        radii = sorted(d)
        lines.append(f"skirt {skirt / 100:.2f} m, {level} mesh")
        for r in radii:
            lines.append(f"  r = {r:.2f} m   Cd {d[r]['cd']:.4f} +/- {d[r]['cd_sd']:.4f}")
        if len(radii) >= 2 and radii[0] <= a.today <= radii[-1]:
            cd = lambda x: float(np.interp(x, radii, [d[q]["cd"] for q in radii]))
            c1 = cd(a.today)
            for r2 in radii:
                if r2 > a.today:
                    cut = (c1 - cd(r2)) / c1 * 100
                    lines.append(f"  cut from r = {a.today:.2f} to {r2:.2f} m: {cut:.1f}% "
                                 f"(mesh uncertainty +/- {MESH_U} points; may be "
                                 f"{BIAS[0]}-{BIAS[1]} points too high)")
                    out.setdefault(f"skirt{skirt}_{level}", {})[f"{a.today}->{r2}"] = cut
        lines.append("")
    # pre-registered mesh check: cut 0.15 -> 0.52 m, coarse against medium
    cuts = {lv: (d[0.15]["cd"] - d[0.52]["cd"]) / d[0.15]["cd"] * 100
            for (sk, lv), d in res.items() if sk == 40 and 0.15 in d and 0.52 in d}
    if "coarse" in cuts and "medium" in cuts:
        diff = abs(cuts["medium"] - cuts["coarse"])
        lines.append(f"Mesh check (cut 0.15 -> 0.52 m): coarse {cuts['coarse']:.1f}%, "
                     f"medium {cuts['medium']:.1f}%, change {diff:.1f} points, "
                     f"{'PASS' if diff < 5 else 'FAIL'}")
    else:
        lines.append("Mesh check: waiting for the medium-mesh runs of r = 0.15 and 0.52 m")
    text = "\n".join(lines)
    print(text)
    with open(os.path.join(HERE, "results_bus_sweep.txt"), "w") as fh:
        fh.write(text + "\n")
    with open(os.path.join(HERE, "results_bus_sweep.json"), "w") as fh:
        json.dump({f"skirt{sk}_{lv}": {str(r): {k: v for k, v in x.items() if k != "cd_history"}
                                       for r, x in d.items()} for (sk, lv), d in res.items()}
                  | {"cuts": out}, fh, indent=1)


if __name__ == "__main__":
    main()
