"""
Randomised invariant testing of the section model and modification models.

    python paper/audit/fuzz.py ROUNDS CARS_PER_ROUND SEED

Even rounds draw geometry inside plausible ranges; odd rounds stretch every
range by 30%. Writes paper/audit/fuzz_results.json (read by make_figures.py)
and prints each failure class with a first example.
"""
import sys, time, json, collections, warnings, re
import os
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
warnings.filterwarnings("ignore")
import numpy as np
from core.panel_solver import ARCHETYPES, solve
from core.geometry import build_profile
from core.modifications import (apply_mod_set, mod_wheel_covers, mod_underbody_panel,
    mod_side_skirts, mod_front_splitter, mod_rear_diffuser, mod_rear_spoiler)

ROUNDS = int(sys.argv[1]) if len(sys.argv) > 1 else 3
N = int(sys.argv[2]) if len(sys.argv) > 2 else 60
SEED = int(sys.argv[3]) if len(sys.argv) > 3 else 0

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


def random_params(rng, stretch=1.0):
    arch = rng.choice(list(ARCHETYPES))
    p = ARCHETYPES[arch].copy()
    for k, (lo, hi) in RANGES.items():
        mid, half = (lo + hi) / 2, (hi - lo) / 2 * stretch
        p[k] = float(rng.uniform(mid - half, mid + half))
    p["trunk_height_norm"] = min(p["trunk_height_norm"], 0.995)
    p["frontal_area_m2"] = float(rng.uniform(0.76, 0.84) * p["width_m"] * p["height_m"])
    p["reference_Cd"] = 0.32
    p["Cd_range"] = (0.29, 0.35)
    return arch, p


def self_intersects(coords):
    a, b = coords[:-1], coords[1:]
    n = len(a)
    d = b - a
    # segment i vs j, skip neighbours
    cross = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    ai, di = a[:, None, :], d[:, None, :]
    aj, dj = a[None, :, :], d[None, :, :]
    den = cross(di, dj)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = cross(aj - ai, dj) / den
        u = cross(aj - ai, di) / den
    hit = (den != 0) & (t > 1e-9) & (t < 1 - 1e-9) & (u > 1e-9) & (u < 1 - 1e-9)
    idx = np.arange(n)
    near = np.abs(idx[:, None] - idx[None, :])
    hit &= (near > 1) & (near < n - 1)
    return bool(hit.any())


def check(p, rng):
    fails = []
    coords, meta = build_profile(p, 500)
    if np.hypot(*(coords[0] - coords[-1])) > 1e-12:
        fails.append("profile not closed")
    if self_intersects(coords):
        fails.append("profile self-intersects")
    r = solve(p)
    comps = ["Cd_pressure", "Cd_friction", "Cd_underbody", "Cd_wheels", "Cd_cooling", "Cd_mirrors"]
    if not np.isfinite(r["Cd"]):
        return ["Cd not finite"], r
    if not 0.18 < r["Cd"] < 0.60:
        fails.append(f"Cd out of car range ({r['Cd']:.3f})")
    if any(r[c] <= 0 for c in comps):
        fails.append("budget component <= 0")
    if r["sep_x"] < 0.5:
        fails.append(f"separation on the FRONT half (sep_x={r['sep_x']:.3f})")
    if r["Cpb"] <= -0.42 + 1e-9 or r["Cpb"] >= -0.12 - 1e-9:
        fails.append(f"Cpb pinned at clip ({r['Cpb']:+.3f})")
    if r["Cd_pressure"] / r["Cd"] < 0.30:
        fails.append("wake no longer dominant")
    # cliff test: 1% nudge of one shape parameter should not move Cd > 5%
    for k in ("rear_window_angle_deg", "trunk_height_norm", "windshield_angle_deg",
              "height_m", "underbody_clearance_norm"):
        q = dict(p)
        q[k] = p[k] * 1.01
        q["trunk_height_norm"] = min(q["trunk_height_norm"], 0.995)
        r2 = solve(q)
        if abs(r2["Cd"] - r["Cd"]) / r["Cd"] > 0.05:
            fails.append(f"CLIFF: +1% {k} moves Cd {r['Cd']:.3f}->{r2['Cd']:.3f}")
    # mesh cliff: 500 vs 700 panels
    r3 = solve(p, n_panels=700)
    if abs(r3["Cd"] - r["Cd"]) / r["Cd"] > 0.05:
        fails.append(f"MESH: 500->700 panels moves Cd {r['Cd']:.3f}->{r3['Cd']:.3f}")
    # modifications
    ms = apply_mod_set(r, ALL_MODS)
    b = ms.budget_final
    if any(b[c] < -1e-12 for c in comps):
        fails.append("mods drove a component negative")
    pct = ms.delta_Cd_total / r["Cd"] * 100
    if not 0 < pct < 26:
        fails.append(f"all-mods reduction {pct:.1f}% outside (0, 26)")
    if ms.Cd_final < 0.20:
        tag = "flagged at runtime" if getattr(ms, "implausible", None) else "NOT flagged"
        fails.append(f"all-mods Cd {ms.Cd_final:.3f} beats production record ({tag})")
    return fails, r


def main():
    rng = np.random.default_rng(SEED)
    totals = collections.Counter()
    per_range = {"in-range": collections.Counter(), "stretched": collections.Counter()}
    n_range = collections.Counter()
    label_of = lambda st: "in-range" if st == 1.0 else "stretched"
    examples = {}
    t0 = time.time()
    n_done = 0
    for rnd in range(ROUNDS):
        stretch = 1.0 if (rnd % 2 == 0 or "inrange" in sys.argv) else 1.3   # odd rounds probe 30% past
        rc = collections.Counter()
        for i in range(N):
            arch, p = random_params(rng, stretch)
            try:
                fails, r = check(p, rng)
            except Exception as e:
                fails = [f"EXCEPTION {type(e).__name__}: {str(e)[:60]}"]
            n_done += 1
            n_range[label_of(stretch)] += 1
            for f in fails:
                key = re.sub(r"[-+]?\d+\.?\d*", "#", f.split(" moves")[0].split("(")[0]).strip()
                if "flagged" in f:
                    key += " [" + f.split("(")[-1].rstrip(")") + "]"
                per_range[label_of(stretch)][key] += 1
                rc[key] += 1
                totals[key] += 1
                if key not in examples:
                    examples[key] = dict(arch=arch, msg=f, params={k: round(v, 4) if isinstance(v, float) else v
                                                                  for k, v in p.items() if k in RANGES or k == "frontal_area_m2"})
        label = "in-range" if stretch == 1.0 else "stretched x1.3"
        print(f"round {rnd+1}/{ROUNDS} ({label}, {N} cars): "
              + (", ".join(f"{k.strip()}={v}" for k, v in rc.most_common()) or "all invariants held"),
              flush=True)
    print(f"\n{n_done} random cars in {time.time()-t0:.0f}s. Failure classes (count, % of cars):")
    for k, v in totals.most_common():
        print(f"  {v:5d}  {v/n_done*100:5.1f}%  {k.strip()}")
    out = dict(seed=SEED, rounds=ROUNDS, per_round=N, n=n_done,
               n_by_range=dict(n_range),
               by_range={r: dict(c) for r, c in per_range.items()}, total=dict(totals))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fuzz_results.json"),
              "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("\nFirst example of each failure class:")
    for k, e in examples.items():
        print(f"  [{e['arch']}] {e['msg']}\n      {e['params']}")


if __name__ == "__main__":
    main()
