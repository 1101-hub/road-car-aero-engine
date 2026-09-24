"""
Re-measure the defects reported in the paper's stress-testing section, on the
code as it was BEFORE the fixes (commit fb2f6d2).

    git archive fb2f6d2 core data web | tar -x -C /tmp/prefix
    python paper/audit/audit_prefix.py /tmp/prefix

Writes paper/audit/prefix_results.json (read by paper/make_figures.py) and a
human-readable log next to it. Every "before the fix" number in the paper comes
from here, so it can be reproduced rather than taken on trust.
"""

import itertools
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PREFIX = os.path.abspath(sys.argv[1])
sys.path.insert(0, PREFIX)            # import the PRE-FIX core package
os.chdir(PREFIX)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np

import core
assert os.path.dirname(os.path.abspath(core.__file__)) == os.path.join(PREFIX, "core"), \
    "not importing the pre-fix code"

from core.panel_solver import INDIAN_CARS, ARCHETYPES, solve_car, solve
from core.modifications import (make_budget, apply_mod_set, mod_wheel_covers,
    mod_underbody_panel, mod_rear_diffuser, mod_rear_spoiler, mod_front_splitter,
    mod_side_skirts)

OUT = {}
LOG = []


def log(msg):
    print(msg, flush=True)
    LOG.append(msg)


FNS = {"wheel_covers": mod_wheel_covers, "underbody_panel": mod_underbody_panel,
       "front_splitter": mod_front_splitter, "side_skirts": mod_side_skirts,
       "rear_spoiler": mod_rear_spoiler, "rear_diffuser": mod_rear_diffuser}
BASE = {k: solve_car(k) for k in INDIAN_CARS}

# ─────────────────────────────────────────────────────────────────────────────
# 1. Recommender page: the JavaScript computeSet() of fb2f6d2, re-implemented
#    line for line, against the Python model of the same commit.
# ─────────────────────────────────────────────────────────────────────────────
from core.recommend_export import MOD_SETTINGS
names = list(MOD_SETTINGS)


def js_compute_set(opts, chosen):
    sel = [o for o in opts if o["feasible"] and o["id"] in chosen]
    d = sum(o["dCd"] for o in sel)
    bonus = 0.0
    if "side_skirts" in chosen and "rear_diffuser" in chosen:
        bonus += d * 0.08
    if "underbody_panel" in chosen and "rear_diffuser" in chosen:
        bonus += d * 0.05
    return d + bonus


rel, worst = [], (0.0, None)
for k, base in BASE.items():
    opts = []
    for mid, kw in MOD_SETTINGS.items():
        r = apply_mod_set(base, [(FNS[mid], kw)]).modifications[0]
        opts.append(dict(id=mid, feasible=bool(r.feasible),
                         dCd=round(max(r.delta_Cd, 0.0) if r.feasible else 0.0, 4)))
    feas = [o["id"] for o in opts if o["feasible"]]      # only these have chips
    for n in range(1, len(feas) + 1):
        for combo in itertools.combinations(feas, n):
            js = js_compute_set(opts, set(combo))
            py = apply_mod_set(base, [(FNS[m], MOD_SETTINGS[m]) for m in combo]).delta_Cd_total
            e = (js - py) / py * 100
            rel.append(e)
            if e > worst[0]:
                worst = (e, (k, combo))
    if k == "tata_nexon":
        js_all = js_compute_set(opts, set(feas))
        py_all = apply_mod_set(base, [(FNS[m], MOD_SETTINGS[m]) for m in feas]).delta_Cd_total
        OUT["web_nexon_all_page_pct"] = js_all / base["Cd"] * 100
        OUT["web_nexon_all_model_pct"] = py_all / base["Cd"] * 100
rel = np.array(rel)
OUT.update(web_n=int(rel.size), web_mean=float(rel.mean()), web_sd=float(rel.std(ddof=1)),
           web_max=float(rel.max()), web_share_over5=float(np.mean(rel > 5) * 100))
log(f"[web] {rel.size} UI-reachable (car, set) pairs: page minus model "
    f"mean {rel.mean():+.1f}% (sd {rel.std(ddof=1):.1f}), max {rel.max():+.1f}% "
    f"({worst[1][0]}, {'+'.join(worst[1][1])}), >5% in {np.mean(rel > 5) * 100:.0f}%; "
    f"Nexon all parts: page {OUT['web_nexon_all_page_pct']:.1f}% vs model "
    f"{OUT['web_nexon_all_model_pct']:.1f}% of Cd")

# ─────────────────────────────────────────────────────────────────────────────
# 2. Spoiler: can it ever cost drag on a stock car?
# ─────────────────────────────────────────────────────────────────────────────
worst_sp = min(
    (mod_rear_spoiler(make_budget(b), chord_m=c, angle_deg=a, span_fraction=s).delta_Cd, k)
    for k, b in BASE.items() for c in np.linspace(0.02, 0.6, 30)
    for a in np.linspace(0.5, 15.0, 30) for s in (0.5, 0.85, 1.0))
big = mod_rear_spoiler(make_budget(BASE["tata_nexon"]), chord_m=2.0, angle_deg=14.9).delta_Cd
OUT.update(spoiler_n=10 * 30 * 30 * 3, spoiler_min=float(worst_sp[0]), spoiler_2m=float(big))
log(f"[spoiler] minimum net dCd over {OUT['spoiler_n']} stock-car settings: {worst_sp[0]:+.5f}; "
    f"2 m chord at 14.9 deg on the Nexon: {big:+.4f}")

# ─────────────────────────────────────────────────────────────────────────────
# 3. Runtime floor: share of random plausible cars pushed below Cd 0.20
# ─────────────────────────────────────────────────────────────────────────────
RANGES = dict(length_m=(3.4, 5.0), height_m=(1.35, 1.95), width_m=(1.60, 1.95),
              windshield_angle_deg=(45, 70), rear_window_angle_deg=(20, 85),
              trunk_height_norm=(0.55, 1.0), underbody_clearance_norm=(0.06, 0.14),
              diffuser_angle_deg=(0.0, 6.0), diffuser_length_norm=(0.05, 0.15),
              plan_taper=(0.75, 0.97))
ALL_MODS = [(mod_wheel_covers, dict(n_wheels_covered=4)),
            (mod_underbody_panel, dict(coverage_fraction=1.0)),
            (mod_side_skirts, dict(height_mm=50.0)),
            (mod_front_splitter, dict(depth_mm=60.0)),
            (mod_rear_diffuser, dict(angle_deg=7.0, length_norm=0.14)),
            (mod_rear_spoiler, dict(chord_m=0.25, angle_deg=8.0))]
rng = np.random.default_rng(12)
N = 300
below = 0
for _ in range(N):
    p = ARCHETYPES[rng.choice(list(ARCHETYPES))].copy()
    for key, (lo, hi) in RANGES.items():
        p[key] = float(rng.uniform(lo, hi))
    p["trunk_height_norm"] = min(p["trunk_height_norm"], 0.995)
    p["frontal_area_m2"] = float(rng.uniform(0.76, 0.84) * p["width_m"] * p["height_m"])
    p["reference_Cd"], p["Cd_range"] = 0.32, (0.29, 0.35)
    ms = apply_mod_set(solve(p), ALL_MODS)
    below += ms.Cd_final < 0.20
frac = below / N
OUT.update(floor_n=N, floor_pct=frac * 100, floor_se=float(np.sqrt(frac * (1 - frac) / N)) * 100,
           floor_enforced=hasattr(ms, "implausible"))
log(f"[floor] {below}/{N} random plausible cars fall below Cd 0.20 with all six parts "
    f"({frac * 100:.1f} +/- {OUT['floor_se']:.1f}%); runtime flag present: {OUT['floor_enforced']}")

# ─────────────────────────────────────────────────────────────────────────────
# 4. Vision confidence flags
# ─────────────────────────────────────────────────────────────────────────────
from core.vision import synthesize_side_view, estimate_car
conf = {}
for k, c in INDIAN_CARS.items():
    m, _ = synthesize_side_view(k)
    conf[k] = estimate_car(m, wheelbase_m=c["wheelbase_m"]).shape.confident
suv = [k for k in INDIAN_CARS if INDIAN_CARS[k]["archetype"] == "suv"]
m, _ = synthesize_side_view("maruti_dzire")
rows, cols = np.where(m.any(axis=1))[0], np.where(m.any(axis=0))[0]
m[rows.max() - 6:rows.max() + 1, cols.min() - 40:cols.max() + 40] = True
e = estimate_car(m, wheelbase_m=INDIAN_CARS["maruti_dzire"]["wheelbase_m"])
OUT.update(vision_suv_confident=int(sum(conf[k] for k in suv)), vision_suv_n=len(suv),
           vision_shadow_cd=float(e.Cd), vision_shadow_confident=bool(e.shape.confident))
log(f"[vision] clean SUV silhouettes flagged confident: {OUT['vision_suv_confident']}/{len(suv)}; "
    f"shadowed Dzire mask: Cd {e.Cd:.3f}, confident={e.shape.confident}")

# ─────────────────────────────────────────────────────────────────────────────
# 5. Coastdown: bias at 10 Hz with the sample-count window
# ─────────────────────────────────────────────────────────────────────────────
from core.coastdown import fit_coastdown, ROTATING_MASS_FACTOR, RHO_AIR, GRAVITY


def sim(M, hz, rng, CdA=0.70, mass=1000.0):
    """Independent RK4 simulator (0.05 s), 0.25 km/h GPS noise, calm air."""
    m_eff, F2, F0 = mass * ROTATING_MASS_FACTOR, 0.5 * RHO_AIR * CdA, 0.012 * mass * GRAVITY
    v, V, dt = np.full(M, 95 / 3.6), [], 0.05
    V.append(v.copy())
    acc = lambda vv: -(F0 + 0.9 * vv + F2 * vv * vv) / m_eff
    while (v > 4.0).any():
        k1 = acc(v); k2 = acc(v + dt / 2 * k1); k3 = acc(v + dt / 2 * k2); k4 = acc(v + dt * k3)
        v = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        V.append(v.copy())
    V = np.array(V); T = np.arange(len(V)) * dt
    out = []
    for j in range(M):
        stop = int(np.argmax(V[:, j] < 4.0))
        ts = np.arange(0.0, T[stop], 1.0 / hz)
        out.append((ts, np.maximum(np.interp(ts, T, V[:, j]) + rng.normal(0, 0.25 / 3.6, ts.size), 0)))
    return out


rng = np.random.default_rng(5)
M = 60
a, b = sim(M, 10.0, rng), sim(M, 10.0, rng)
est = np.array([fit_coastdown([x, y], 1000.0).CdA_m2 for x, y in zip(a, b)])
OUT.update(coast_n=M, coast_bias=float(est.mean() / 0.70 * 100 - 100),
           coast_bias_se=float(est.std(ddof=1) / np.sqrt(M) / 0.70 * 100))
log(f"[coastdown] 10 Hz, {M} run-pairs: CdA bias {OUT['coast_bias']:+.1f} "
    f"+/- {OUT['coast_bias_se']:.1f}% (standard error)")

with open(os.path.join(HERE, "prefix_results.json"), "w", encoding="utf-8") as fh:
    json.dump(OUT, fh, indent=1)
with open(os.path.join(HERE, "prefix_results.txt"), "w", encoding="utf-8") as fh:
    fh.write("Pre-fix audit of commit fb2f6d2 (extracted with git archive)\n"
             + "\n".join(LOG) + "\n")
print("saved paper/audit/prefix_results.json")
