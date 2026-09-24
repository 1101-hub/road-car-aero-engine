"""
Generate every figure, table and quoted number in the paper from the code.

    python paper/make_figures.py            # everything (about 25 min)
    python paper/make_figures.py --quick    # skip the coastdown Monte Carlo

Outputs:
    paper/figures/*.pdf          single-panel vector figures (no titles)
    paper/generated/numbers.tex  \\newcommand macros for every number the text quotes
    paper/generated/*.tex        table bodies

Numbers about the code BEFORE its fixes are read from paper/audit/
prefix_results.json (paper/audit/audit_prefix.py), and the randomised-testing
numbers from paper/audit/fuzz_results.json (paper/audit/fuzz.py).
"""

import json
import os
import re
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
os.chdir(ROOT)
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.optimize import least_squares

import core.panel_solver as ps
import core.geometry as geo
from core.panel_solver import (INDIAN_CARS, ARCHETYPES, get_car_params, solve,
                               solve_car, N_PANELS, validate_dalembert)

QUICK = "--quick" in sys.argv
FIG = os.path.join(HERE, "figures")
GEN = os.path.join(HERE, "generated")
AUD = os.path.join(HERE, "audit")
os.makedirs(FIG, exist_ok=True)
os.makedirs(GEN, exist_ok=True)

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight", "pdf.fonttype": 42,
})
C1, C2, C3, C4, GREY = "#1f5fa8", "#d2691e", "#2e8b57", "#8b3a8b", "#8a8a8a"
CLASS_COLOR = {"hatchback": C1, "sedan": C2, "suv": C3}
W1 = (3.3, 2.5)                                   # one-column panel size, inches

MACROS = {}
T0 = time.time()
RNG = np.random.default_rng(20260923)


def tminus(text):
    """A leading hyphen prints as a hyphen in LaTeX text; use a true minus."""
    return "\\ensuremath{-}" + text[1:] if text.startswith("-") else text


def mac(name, value):
    assert name.isalpha(), name
    MACROS[name] = tminus(value)


def log(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def save(fig, name):
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, name))
    plt.close(fig)


def short(key):
    return INDIAN_CARS[key]["display_name"].split("(")[0].replace("Maruti Suzuki ", "").strip()


def nz(text):
    """Never print a negative zero: '-0.0' becomes '+0.0'."""
    return "+" + text[1:] if re.fullmatch(r"-0(\.0+)?", text) else text


def pm(v, u, fmt="{:.3f}"):
    """value +/- uncertainty; the value may be signed, the uncertainty never is."""
    return f"{tminus(nz(fmt.format(v)))}\\,$\\pm$\\,{fmt.replace('+', '').format(abs(u))}"


rms = lambda e: float(np.sqrt(np.mean(np.square(e))))


def boot_se(values, stat=rms, n=2000):
    v = np.asarray(values)
    idx = RNG.integers(0, len(v), (n, len(v)))
    return float(np.std([stat(v[i]) for i in idx], ddof=1))


MEAS = [k for k in INDIAN_CARS if "estimat" not in INDIAN_CARS[k]["Cd_source"].lower()]
REF_ROUND = 0.005          # reported Cd are quoted to two decimals

# ════════════════════════════════════════════════════════════════
# 1. MESH: per-car discretisation uncertainty, convergence figure
# ════════════════════════════════════════════════════════════════
log("mesh convergence")
N_FIT = np.array([1000, 1500, 2000, 3000], float)
pred, u_mesh, r2_fit = {}, {}, {}
for k in INDIAN_CARS:
    p, _ = get_car_params(k)
    cds = np.array([solve(p, n_panels=int(n))["Cd"] for n in N_FIT])
    A = np.column_stack([np.ones_like(N_FIT), 1.0 / N_FIT])
    (a_inf, b_n), *_ = np.linalg.lstsq(A, cds, rcond=None)
    fit = A @ [a_inf, b_n]
    r2_fit[k] = 1 - np.sum((cds - fit) ** 2) / np.sum((cds - cds.mean()) ** 2)
    pred[k] = float(cds[1])                        # N_PANELS = 1500
    u_mesh[k] = abs(pred[k] - a_inf)
assert N_PANELS == 1500
mac("nPanels", str(N_PANELS))
rel_mesh = [u_mesh[k] / pred[k] * 100 for k in INDIAN_CARS]
mac("meshRelMax", f"{max(rel_mesh):.1f}")
mac("meshRelMean", f"{np.mean(rel_mesh):.1f}")
mac("meshRsqMin", f"{min(r2_fit.values()):.3f}")

for name, p in ARCHETYPES.items():
    mac(f"dal{name.capitalize()}", f"{validate_dalembert(p)['Cd_attached']:+.4f}")

NS = [300, 500, 800, 1000, 1500, 2000, 3000]
orig_round = geo._round_nose
conv = {}
for k in ("honda_city", "maruti_swift", "tata_nexon"):
    p, _ = get_car_params(k)
    fil = [solve(p, n_panels=n)["Cd"] for n in NS]
    geo._round_nose = lambda u, l, r, **kw: (u, l)
    try:
        sh = [solve(p, n_panels=n) for n in NS]
    finally:
        geo._round_nose = orig_round
    conv[k] = (fil, [s["Cd"] for s in sh], [s["sep_x"] for s in sh])
c_sh = conv["honda_city"][1]
mac("citySharpFive", f"{c_sh[NS.index(500)]:.3f}")
mac("citySharpThousand", f"{c_sh[NS.index(1000)]:.3f}")
mac("citySharpSep", f"{conv['honda_city'][2][NS.index(1000)]:.3f}")
mac("cityFilThousand", f"{conv['honda_city'][0][NS.index(1000)]:.3f}")
mac("cityFilFive", f"{conv['honda_city'][0][NS.index(500)]:.3f}")
mac("swiftSharpThree", f"{conv['maruti_swift'][1][NS.index(3000)]:.3f}")
mac("swiftFilThree", f"{conv['maruti_swift'][0][NS.index(3000)]:.3f}")

fig, ax = plt.subplots(figsize=W1)
for (k, (fil, sh, _)), col in zip(conv.items(), (C2, C1, C3)):
    ax.plot(NS, fil, "-o", color=col, ms=3, lw=1.2, label=short(k))
    ax.plot(NS, sh, "--", color=col, lw=1, alpha=0.8)
ax.set_xscale("log")
ax.set_xticks([300, 500, 1000, 1500, 3000])
ax.set_xticklabels(["300", "500", "1000", "1500", "3000"])
ax.minorticks_off()
ax.axvline(N_PANELS, color=GREY, lw=0.6, ls=":")
ax.set_xlabel("number of panels $N$"); ax.set_ylabel("$C_d$")
ax.plot([], [], "k-", lw=1, label="filleted nose")
ax.plot([], [], "k--", lw=1, label="sharp nose")
ax.legend(frameon=False, fontsize=7, ncol=2, loc="lower left")
save(fig, "mesh.pdf")

# Forced separation placed on the old 400-point grid (the code before the fix).
_orig_find = ps.find_separation


def _grid_forced_separation(Cp, pg, meta, Re_L):
    sep, peak = _orig_find(Cp, pg, meta, Re_L)
    n_up = meta["n_upper"]
    s_panel = np.concatenate([[0.0], np.cumsum(pg["ds"])])[:-1][:n_up]
    x_panel = pg["xc"][:n_up]
    if pg["xc"][sep] < ps.X_TAIL - 1e-9:
        return sep, peak                             # Stratford fired: unchanged
    s_grid = np.linspace(s_panel[0], s_panel[-1], 400)
    x_grid = np.interp(s_grid, s_panel, x_panel)
    g = min(int(np.searchsorted(x_grid, ps.X_TAIL)), 399)
    return int(np.argmin(np.abs(s_panel - s_grid[g]))), peak


p_sw, _ = get_car_params("maruti_swift")
ps.find_separation = _grid_forced_separation
try:
    snap = {n: solve(p_sw, n_panels=n)["Cd"] for n in (2400, 2700)}
finally:
    ps.find_separation = _orig_find
mac("snapTwoFour", f"{snap[2400]:.4f}")
mac("snapTwoSeven", f"{snap[2700]:.4f}")
mac("snapPct", f"{(snap[2700] / snap[2400] - 1) * 100:.1f}")

# ════════════════════════════════════════════════════════════════
# 2. VALIDATION + LEAVE-ONE-OUT
# ════════════════════════════════════════════════════════════════
log("validation")
feat = {}
for k in INDIAN_CARS:
    p, car = get_car_params(k)
    r = solve(p)
    pg, meta, Cp, sep = r["pg"], r["meta"], r["Cp"], r["sep_idx"]
    wake = np.zeros(pg["n"], bool)
    wake[sep:meta["n_upper"] + meta["n_base"] - 1] = True
    nx = np.cos(pg["beta"])
    y = meta["base_height_ratio"]
    cl = p["underbody_clearance_norm"] * p["height_m"]
    feat[k] = dict(
        a=float(-np.sum((Cp * nx * pg["ds"])[~wake])),
        b=float(np.sum((nx * pg["ds"])[wake])),
        g=p["length_m"] * p["width_m"] * p["plan_taper"] / p["frontal_area_m2"],
        x=(-r["Cpb"] - ps.CPB_C0 - ps.CPB_C2 * y) / ps.CPB_C1, y=y,
        u=r["Cf"] * p["length_m"] * p["width_m"] / p["frontal_area_m2"]
        * (cl / ps.CLEARANCE_REF_M) ** 0.5,
        rest=r["Cd_friction"] + r["Cd_wheels"] + r["Cd_cooling"] + r["Cd_mirrors"],
        ref=car["reference_Cd"])


def model(th, f):
    K3D, C0, C1_, C2_, KR = th
    cpb = -np.clip(C0 + C1_ * f["x"] + C2_ * f["y"], 0.12, 0.42)
    return K3D * (f["a"] - cpb * f["b"]) * f["g"] + KR * f["u"] + f["rest"]


TH0 = np.array([ps.K_3D, ps.CPB_C0, ps.CPB_C1, ps.CPB_C2, ps.K_ROUGH])
assert max(abs(model(TH0, feat[k]) - pred[k]) for k in INDIAN_CARS) < 1e-9
LB, UB = [0.30, 0.0, 0.0, 0.0, 1.0], [0.50, 0.4, 0.6, 0.5, 6.0]
res = lambda th, ks: [(model(th, feat[k]) - feat[k]["ref"]) / feat[k]["ref"] for k in ks]

err = {k: (pred[k] - feat[k]["ref"]) / feat[k]["ref"] for k in INDIAN_CARS}
u_err = {k: np.hypot(u_mesh[k] / feat[k]["ref"], pred[k] * REF_ROUND / feat[k]["ref"] ** 2)
         for k in INDIAN_CARS}
fit_all = least_squares(lambda th: res(th, MEAS), TH0, bounds=(LB, UB))
sv = np.linalg.svd(fit_all.jac, compute_uv=False)
loo, b_mean, b_class = {}, {}, {}
for h in MEAS:
    tr = [k for k in MEAS if k != h]
    f = least_squares(lambda th: res(th, tr), TH0, bounds=(LB, UB))
    loo[h] = (model(f.x, feat[h]) - feat[h]["ref"]) / feat[h]["ref"]
    b_mean[h] = (np.mean([feat[k]["ref"] for k in tr]) - feat[h]["ref"]) / feat[h]["ref"]
    same = [feat[k]["ref"] for k in tr
            if INDIAN_CARS[k]["archetype"] == INDIAN_CARS[h]["archetype"]] or \
        [feat[k]["ref"] for k in tr]
    b_class[h] = (np.mean(same) - feat[h]["ref"]) / feat[h]["ref"]

stats = {"In": [err[k] for k in MEAS], "Loo": list(loo.values()),
         "MeanOthers": list(b_mean.values()), "ClassOthers": list(b_class.values())}
for tag, e in stats.items():
    mac(f"rms{tag}", f"{rms(e) * 100:.1f}")
    mac(f"rms{tag}Se", f"{boot_se(e) * 100:.1f}")
mac("nMeas", str(len(MEAS)))
refs_meas = np.array([feat[k]["ref"] for k in MEAS])
mac("refMin", f"{refs_meas.min():.2f}")
mac("refMax", f"{refs_meas.max():.2f}")
mac("refSdPct", f"{np.std(refs_meas, ddof=1) / refs_meas.mean() * 100:.1f}")
mac("nEst", str(len(INDIAN_CARS) - len(MEAS)))
mac("maxIn", f"{max(abs(err[k]) for k in MEAS) * 100:.1f}")
mac("biasIn", f"{np.mean([err[k] for k in MEAS]) * 100:+.1f}")
mac("condJac", f"{sv[0] / sv[-1]:.0f}")
mac("svAll", ", ".join(f"{s:.3f}" for s in sv))
for k, tag in (("hyundai_creta", "Creta"), ("maruti_swift", "Swift"), ("hyundai_i20", "Itwenty"),
               ("honda_city", "City"), ("maruti_dzire", "Dzire"), ("tata_altroz", "Altroz")):
    mac(f"err{tag}", f"{err[k] * 100:+.1f}")
    mac(f"cd{tag}", f"{pred[k]:.3f}")
    mac(f"ucd{tag}", f"{u_mesh[k]:.3f}")
mac("errSuvMeanEst", f"{np.mean([err[k] for k in INDIAN_CARS if INDIAN_CARS[k]['archetype'] == 'suv']) * 100:+.1f}")

with open(os.path.join(GEN, "validation_table.tex"), "w", encoding="utf-8") as fh:
    for k, c in INDIAN_CARS.items():
        est = k not in MEAS
        loo_s = pm(loo[k] * 100, u_err[k] * 100, "{:+.1f}") if k in loo else "--"
        ref = f"{c['reference_Cd']:.3f}\\,$\\pm$\\,0.005" + (r"$^\dagger$" if est else "")
        fh.write(f"{short(k)} & {c['archetype']} & {ref} & {pm(pred[k], u_mesh[k])} & "
                 f"{pm(err[k] * 100, u_err[k] * 100, '{:+.1f}')} & {loo_s} \\\\\n")

lo, hi = 0.25, 0.44
fig, ax = plt.subplots(figsize=W1)
ax.fill_between([lo, hi], [lo * 0.9, hi * 0.9], [lo * 1.1, hi * 1.1], color="#e8eef6", lw=0)
ax.plot([lo, hi], [lo, hi], color=GREY, lw=0.8)
for k, c in INDIAN_CARS.items():
    m = k in MEAS
    ax.errorbar(c["reference_Cd"], pred[k], xerr=REF_ROUND, yerr=u_mesh[k], fmt="none",
                ecolor=CLASS_COLOR[c["archetype"]], lw=0.8)
    ax.scatter(c["reference_Cd"], pred[k], s=24, zorder=3, lw=1.2,
               facecolor=CLASS_COLOR[c["archetype"]] if m else "white",
               edgecolor=CLASS_COLOR[c["archetype"]])
for a, col in CLASS_COLOR.items():
    ax.scatter([], [], color=col, s=20, label=a)
ax.scatter([], [], facecolor="white", edgecolor="k", s=20, label="estimated reference")
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("reported $C_d$"); ax.set_ylabel("predicted $C_d$")
ax.legend(frameon=False, loc="upper left", fontsize=7)
save(fig, "validation_scatter.pdf")

fig, ax = plt.subplots(figsize=W1)
labels = ["model\n(in sample)", "model\n(LOO)", "mean of\nothers", "class mean\nof others"]
vals = [rms(e) * 100 for e in stats.values()]
ses = [boot_se(e) * 100 for e in stats.values()]
ax.bar(range(4), vals, yerr=ses, capsize=3, color=[C1, C1, GREY, GREY], alpha=0.9,
       error_kw=dict(lw=0.8))
ax.set_xticks(range(4)); ax.set_xticklabels(labels, fontsize=7)
ax.set_ylabel("RMS relative error (%)")
save(fig, "validation_rms.pdf")

# ════════════════════════════════════════════════════════════════
# 3. DRIVE CYCLE
# ════════════════════════════════════════════════════════════════
log("drive cycle")
import core.wltp as W
mac("annualKm", f"{W.ANNUAL_KM:,}".replace(",", "{,}"))
mac("petrolInr", f"{W.FUEL_PRICE_INR['petrol']:.2f}")
mac("dieselInr", f"{W.FUEL_PRICE_INR['diesel']:.2f}")
t_o, v_o = W.build_wltp_cycle()
_orig = W.load_official_trace
W.load_official_trace = lambda *a, **k: None
try:
    t_r, v_r = W.build_wltp_cycle()
finally:
    W.load_official_trace = _orig
moment = lambda v: float(np.sum(v ** 3) / np.sum(v))
mac("cycleOver", f"{(moment(v_r) / moment(v_o) - 1) * 100:.1f}")
mac("momentOfficial", f"{moment(v_o):.1f}")
mac("momentRecon", f"{moment(v_r):.1f}")
phase_err = {}
for name, (t0, t1, d, vm) in W.WLTC_SPEC.items():
    mo, mr = (t_o >= t0) & (t_o < t1), (t_r >= t0) & (t_r < t1)
    phase_err[name] = (moment(v_r[mr]) / moment(v_o[mo]) - 1) * 100
    mac("cycleOver" + "".join(w.capitalize() for w in name.split("_")), f"{phase_err[name]:+.1f}")
mac("reconMaxAccel", f"{np.max(np.abs(np.diff(v_r))):.1f}")
mac("officialMaxAccel", f"{np.max(np.diff(v_o)):.2f}")
mac("officialMaxDecel", f"{-np.min(np.diff(v_o)):.2f}")

fig, ax = plt.subplots(figsize=(6.6, 2.1))
ax.plot(t_o, v_o * 3.6, color=C1, lw=0.8, label="official WLTC Class 3b trace")
ax.plot(t_r, v_r * 3.6, color=C2, lw=0.8, alpha=0.85, label="calibrated waypoint reconstruction")
for name, (t0, t1, _, _) in W.WLTC_SPEC.items():
    ax.axvline(t1, color=GREY, lw=0.4, ls=":")
ax.set_ylim(0, 160)
ax.set_xlabel("time $t$ (s)"); ax.set_ylabel("speed $v$ (km/h)")
ax.legend(frameon=False, ncol=2, loc="upper left")
save(fig, "cycle_speed.pdf")

fig, ax = plt.subplots(figsize=(6.6, 1.9))
cum = lambda v: np.cumsum(v ** 3) / np.sum(v_o ** 3)
ax.plot(t_o, cum(v_o), color=C1, lw=1, label="official")
ax.plot(t_r, cum(v_r), color=C2, lw=1, label="reconstruction")
for name, (t0, t1, _, _) in W.WLTC_SPEC.items():
    ax.axvline(t1, color=GREY, lw=0.4, ls=":")
ax.set_xlabel("time $t$ (s)")
ax.set_ylabel(r"$\int_0^t v^3\,dt'$ / official total")
ax.legend(frameon=False, loc="upper left")
save(fig, "cycle_energy.pdf")

# ════════════════════════════════════════════════════════════════
# 4. MODIFICATIONS: spoiler curves + recommendations
# ════════════════════════════════════════════════════════════════
log("modifications and recommendations")
from core.modifications import make_budget, mod_rear_spoiler, SPOILER_MAX_CPB_RISE
from core.optimizer import run_grid_search, pareto_filter, assign_tiers, pick_representatives

fig, ax = plt.subplots(figsize=W1)
h = np.linspace(0.001, 0.25, 500)
for k, col, tag in (("honda_city", C2, "City"), ("maruti_swift", C1, "Swift"),
                    ("tata_nexon", C3, "Nexon")):
    base = solve_car(k)
    ang = 10.0
    net = np.array([mod_rear_spoiler(make_budget(base), chord_m=hh / np.sin(np.radians(ang)),
                                     angle_deg=ang).delta_Cd for hh in h])
    i = int(np.argmax(net))
    zero = h[np.where((net[:-1] > 0) & (net[1:] <= 0))[0][0] + 1]
    mac(f"spOpt{tag}", f"{h[i] * 1000:.0f}")
    mac(f"spMax{tag}", f"{net[i]:.4f}")
    mac(f"spZero{tag}", f"{zero * 1000:.0f}")
    ax.plot(h * 1000, net, color=col, lw=1.3, label=short(k))
ax.axhline(0, color=GREY, lw=0.6)
ax.set_xlabel(r"effective spoiler height $c\sin\alpha$ (mm)")
ax.set_ylabel(r"net $\Delta C_d$ (positive: drag reduced)")
ax.legend(frameon=False)
save(fig, "spoiler.pdf")
mac("spoilerMax", f"{SPOILER_MAX_CPB_RISE:.2f}")

LBL = {"wheel_covers": "covers", "underbody_panel": "panel", "side_skirts": "skirts",
       "front_splitter": "splitter", "rear_diffuser": "diffuser", "rear_spoiler": "spoiler"}
fleet_rows, swift_rows = [], []
for k in INDIAN_CARS:
    sols = run_grid_search(k)
    reps = pick_representatives(assign_tiers(pareto_filter(sols)))
    legal = max(run_grid_search(k, legal_only=True), key=lambda s: s.delta_L_100km)
    top = reps[max(reps)]
    fleet_rows.append(
        f"{short(k)} & {pm(pred[k], u_mesh[k])} & {pm(legal.delta_Cd, legal.delta_Cd_unc)} & "
        f"{pm(legal.delta_L_100km, legal.delta_L_unc, '{:.2f}')} & "
        f"{legal.annual_saving_INR:,.0f}\\,$\\pm$\\,{legal.annual_saving_unc:,.0f} & "
        f"{' + '.join(LBL[m] for m in top.mod_names)} & {pm(top.delta_Cd, top.delta_Cd_unc)} \\\\\n")
    if k == "maruti_swift":
        for t, s in sorted(reps.items()):
            pb = s.payback
            pb_s = (f"{pb.payback_low_yr:.1f}--{pb.payback_high_yr:.1f}"
                    if pb.payback_high_yr is not None else f"$\\ge${pb.payback_low_yr:.1f}")
            swift_rows.append(
                f"{t} & {' + '.join(LBL[m] for m in s.mod_names)} & "
                f"{pm(s.delta_Cd, s.delta_Cd_unc)} & {pm(s.delta_L_100km, s.delta_L_unc, '{:.2f}')} & "
                f"{s.annual_saving_INR:,.0f}\\,$\\pm$\\,{s.annual_saving_unc:,.0f} & "
                f"{pb.cost_low_INR:,.0f}--{pb.cost_high_INR:,.0f} & {pb_s} & {s.complexity_score:.2f} \\\\\n")
            if t == 2:
                mac("swiftTwoRs", f"{s.annual_saving_INR:,.0f}".replace(",", "{,}"))
                mac("swiftTwoRsSe", f"{s.annual_saving_unc:,.0f}".replace(",", "{,}"))
                mac("swiftTwoL", f"{s.delta_L_100km:.2f}")
                mac("swiftTwoLSe", f"{s.delta_L_unc:.2f}")
                mac("swiftTwodCd", f"{s.delta_Cd:.3f}")
                mac("swiftTwodCdSe", f"{s.delta_Cd_unc:.3f}")
                mac("swiftTwoPct", f"{s.delta_Cd / pred[k] * 100:.1f}")
            if t == 1:
                mac("swiftOnePct", f"{s.delta_Cd / pred[k] * 100:.1f}")
    if k == "tata_nexon":
        mac("nexonTopPct", f"{top.delta_Cd / pred[k] * 100:.1f}")

# Underbody panel alone and the underbody component, as shares of Cd, for the
# comparison with wind-tunnel measurements in the Discussion.
from core.modifications import apply_mod_set, mod_underbody_panel
panel_pct, under_pct = {}, {}
for k in INDIAN_CARS:
    b = solve_car(k)
    ms = apply_mod_set(b, [(mod_underbody_panel, dict(coverage_fraction=1.0))])
    panel_pct[k] = ms.delta_Cd_total / b["Cd"] * 100
    under_pct[k] = b["Cd_underbody"] / b["Cd"] * 100
mac("panelPctSwift", f"{panel_pct['maruti_swift']:.1f}")
mac("panelPctMin", f"{min(panel_pct.values()):.1f}")
mac("panelPctMax", f"{max(panel_pct.values()):.1f}")
mac("underPctMin", f"{min(under_pct.values()):.1f}")
mac("underPctMax", f"{max(under_pct.values()):.1f}")
with open(os.path.join(GEN, "fleet_table.tex"), "w", encoding="utf-8") as fh:
    fh.writelines(fleet_rows)
with open(os.path.join(GEN, "swift_table.tex"), "w", encoding="utf-8") as fh:
    fh.writelines(swift_rows)

# ════════════════════════════════════════════════════════════════
# 5. 3D PANEL MODEL: sphere + Ahmed sweep (default and refined meshes)
# ════════════════════════════════════════════════════════════════
log("3D panel model")
from core.aero_3d import validate_sphere, make_ahmed_body, solve_3d, AHMED_PUBLISHED_CD
sph = validate_sphere(3, verbose=False)
mac("sphereTris", str(sph["n_tris"]))
mac("sphereErr", f"{sph['mean_abs_err']:.4f}")
mac("sphereErrMax", f"{sph['max_abs_err']:.3f}")
mant, expo = f"{sph['net_force']:.1e}".split("e")
mac("sphereForce", f"\\ensuremath{{{mant}\\times10^{{{int(expo)}}}}}")
angles = [0.0, 12.5, 25.0, 30.0, 35.0, 40.0]
TAG = {0.0: "Zero", 12.5: "Twelve", 25.0: "TwentyFive", 30.0: "Thirty",
       35.0: "ThirtyFive", 40.0: "Forty"}
ahm, ahm_u, ahm_s = [], [], []
for a in angles:
    d = solve_3d(make_ahmed_body(a), L_ref=1.044).Cd
    fine = solve_3d(make_ahmed_body(a, n_len=30, n_wid=14, n_hgt=14), L_ref=1.044).Cd
    sharp = solve_3d(make_ahmed_body(a, plan_rounding=False), L_ref=1.044).Cd
    ahm.append(d); ahm_u.append(abs(d - fine)); ahm_s.append(sharp)
    mac(f"ahmed{TAG[a]}", f"{d:.3f}")
    mac(f"ahmedU{TAG[a]}", f"{abs(d - fine):.3f}")
    mac(f"ahmedErr{TAG[a]}", nz(f"{(d - AHMED_PUBLISHED_CD[a]) / AHMED_PUBLISHED_CD[a] * 100:+.1f}"))
mac("ahmedSharpZero", f"{ahm_s[0]:.3f}")
mac("ahmedTris", str(len(make_ahmed_body(0.0).tris)))
mac("ahmedTrisFine", str(len(make_ahmed_body(0.0, n_len=30, n_wid=14, n_hgt=14).tris)))

fig, ax = plt.subplots(figsize=W1)
pub = [AHMED_PUBLISHED_CD[a] for a in angles]
ax.plot(angles, pub, "ks-", ms=4, lw=1, label="experiment (Ahmed et al.)")
ax.errorbar(angles, ahm, yerr=ahm_u, fmt="o-", color=C1, ms=4, lw=1.2, capsize=2,
            label="3D panel model")
ax.plot(angles, ahm_s, "o--", color=GREY, ms=3, lw=1, label="no plan-view nose rounding")
ax.set_xlabel(r"rear slant angle $\varphi$ ($^\circ$)"); ax.set_ylabel("$C_d$")
ax.set_ylim(0.20, 0.54)
ax.legend(frameon=False, fontsize=7, loc="upper right")
save(fig, "ahmed.pdf")

# ════════════════════════════════════════════════════════════════
# 6. SILHOUETTE READER under photo-like defects
# ════════════════════════════════════════════════════════════════
log("silhouette reader")
from scipy import ndimage
from core.vision import synthesize_side_view, estimate_car


def shadow(m):
    m = m.copy()
    rows, cols = np.where(m.any(axis=1))[0], np.where(m.any(axis=0))[0]
    m[rows.max() - 6:rows.max() + 1, cols.min() - 40:cols.max() + 40] = True
    return m


cases = [
    ("clean rendered silhouette", lambda m: m),
    (r"camera roll $2^\circ$", lambda m: ndimage.rotate(m.astype(float), 2, order=0, reshape=True) > .5),
    (r"camera roll $5^\circ$", lambda m: ndimage.rotate(m.astype(float), 5, order=0, reshape=True) > .5),
    (r"horizontal compression $\cos 35^\circ$", lambda m: ndimage.zoom(m.astype(float), (1, np.cos(np.radians(35))), order=0) > .5),
    ("mask dilated by 4 pixels", lambda m: ndimage.binary_dilation(m, iterations=4)),
    ("mask eroded by 4 pixels", lambda m: ndimage.binary_erosion(m, iterations=4)),
    ("ground shadow joined to mask", shadow),
]
with open(os.path.join(GEN, "vision_table.tex"), "w", encoding="utf-8") as fh:
    for label, fn in cases:
        errs, cls, conf = [], 0, 0
        for k, c in INDIAN_CARS.items():
            m, _ = synthesize_side_view(k)
            e = estimate_car(fn(m), wheelbase_m=c["wheelbase_m"])
            errs.append(abs(e.Cd - pred[k]) / pred[k] * 100)
            cls += e.archetype == c["archetype"]
            conf += e.shape.confident
        fh.write(f"{label} & {pm(np.mean(errs), np.std(errs, ddof=1), '{:.1f}')} & "
                 f"{np.max(errs):.1f} & {cls}/10 & {conf}/10 \\\\\n")
        if label.startswith("ground shadow"):
            mac("visionShadowClass", str(cls))
            mac("visionShadowConf", str(conf))
        if label.startswith("clean"):
            mac("visionMean", f"{np.mean(errs):.1f}")
            mac("visionSd", f"{np.std(errs, ddof=1):.1f}")
            mac("visionMax", f"{np.max(errs):.1f}")

# ════════════════════════════════════════════════════════════════
# 7. COASTDOWN ESTIMATOR: Monte Carlo
# ════════════════════════════════════════════════════════════════
from core.coastdown import fit_coastdown, ROTATING_MASS_FACTOR, RHO_AIR, GRAVITY, air_density


def sim_batch(M, CdA=0.70, Crr=0.012, mass=1000.0, v0_kmh=95.0, noise_kmh=0.25,
              slope_pct=0.0, gust_ms=0.0, rho=RHO_AIR, hz=1.0, rng=None):
    """Independent vectorised simulator (RK4, 0.05 s) with Ornstein-Uhlenbeck
    gusts of 10 s correlation time. It shares no code with the estimator."""
    m_eff = mass * ROTATING_MASS_FACTOR
    F2 = 0.5 * rho * CdA
    slope = np.broadcast_to(np.asarray(slope_pct, float), (M,))
    F0 = Crr * mass * GRAVITY + mass * GRAVITY * slope / 100.0
    dt, v, g = 0.05, np.full(M, v0_kmh / 3.6), np.zeros(M)
    V = [v.copy()]

    def acc(vv, w):
        va = vv + w
        return -(F0 + 0.9 * vv + F2 * va * np.abs(va)) / m_eff
    for _ in range(8000):
        g += -g / 10.0 * dt + gust_ms * np.sqrt(2 * dt / 10.0) * rng.normal(size=M)
        k1 = acc(v, g); k2 = acc(v + 0.5 * dt * k1, g)
        k3 = acc(v + 0.5 * dt * k2, g); k4 = acc(v + dt * k3, g)
        v = v + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        V.append(v.copy())
        if (v < 4.0).all():
            break
    V = np.array(V)
    T = np.arange(len(V)) * dt
    out = []
    for j in range(M):
        stop = int(np.argmax(V[:, j] < 4.0)) or len(V) - 1
        ts = np.arange(0.0, T[stop], 1.0 / hz)
        vs = np.interp(ts, T, V[:, j]) + rng.normal(0, noise_kmh / 3.6, len(ts))
        out.append((ts, np.maximum(vs, 0)))
    return out


def trials(N, pairs, rho_fit=RHO_AIR, **kw):
    rng = kw.pop("rng")
    s = rng.uniform(-0.5, 0.5, N * pairs)
    up = sim_batch(N * pairs, slope_pct=s, rng=rng, **kw)
    dn = sim_batch(N * pairs, slope_pct=-s, rng=rng, **kw)
    est, unc = [], []
    for i in range(N):
        sl = slice(i * pairs, (i + 1) * pairs)
        f = fit_coastdown(up[sl] + dn[sl], 1000, rho=rho_fit)
        est.append(f.CdA_m2); unc.append(f.CdA_unc_m2)
    return np.array(est), np.array(unc)


if QUICK:
    log("coastdown Monte Carlo skipped (--quick): earlier numbers kept")
else:
    log("coastdown Monte Carlo")
    rng = np.random.default_rng(20260923)
    NC = 120
    mac("coastN", str(NC))
    with open(os.path.join(GEN, "coast_coverage.tex"), "w", encoding="utf-8") as fh:
        for gust in (0.0, 1.0):
            for pairs in (1, 2, 4):
                est, unc = trials(NC, pairs, gust_ms=gust, rng=rng)
                bias = np.mean(est) / 0.7 * 100 - 100
                bias_se = np.std(est, ddof=1) / np.sqrt(NC) / 0.7 * 100
                sd, sd_se = np.std(est, ddof=1), np.std(est, ddof=1) / np.sqrt(2 * (NC - 1))
                cov = np.mean(np.abs(est - 0.7) < unc)
                fh.write(f"{gust:.1f} & {pairs} & {pm(bias, bias_se, '{:+.1f}')} & "
                         f"{pm(sd, sd_se, '{:.3f}')} & "
                         f"{pm(np.mean(unc), np.std(unc, ddof=1) / np.sqrt(NC), '{:.3f}')} & "
                         f"{pm(cov * 100, np.sqrt(cov * (1 - cov) / NC) * 100, '{:.0f}')} \\\\\n")
    N10 = 80
    est10, _ = trials(N10, 1, hz=10.0, rng=rng)
    mac("coastTenHzBias", f"{np.mean(est10) / 0.7 * 100 - 100:+.1f}")
    mac("coastTenHzBiasSe", f"{np.std(est10, ddof=1) / np.sqrt(N10) / 0.7 * 100:.1f}")
    mac("coastTenHzN", str(N10))
    rho_hot = air_density(35.0, 300.0)
    esth, _ = trials(N10, 1, rho=rho_hot, rho_fit=rho_hot, rng=rng)
    mac("coastHotBias", f"{np.mean(esth) / 0.7 * 100 - 100:+.1f}")
    mac("coastHotBiasSe", f"{np.std(esth, ddof=1) / np.sqrt(N10) / 0.7 * 100:.1f}")
    mac("rhoHot", f"{rho_hot:.3f}")

    NR = 50
    mac("coastResN", str(NR))
    mac("coastResRelSe", f"{100 / np.sqrt(2 * (NR - 1)):.1f}")
    series = [("1 Hz, calm", dict(hz=1.0, gust_ms=0.0), C2, "OneCalm"),
              ("10 Hz, calm", dict(hz=10.0, gust_ms=0.0), C1, "TenCalm"),
              ("10 Hz, gust sd 0.5 m/s", dict(hz=10.0, gust_ms=0.5), C3, "TenGustHalf"),
              ("10 Hz, gust sd 1.0 m/s", dict(hz=10.0, gust_ms=1.0), C4, "TenGustOne")]
    PAIRS = [1, 2, 4, 8]
    fig, ax = plt.subplots(figsize=W1)
    for label, kw, col, tag in series:
        mdd = []
        for pairs in PAIRS:
            est, unc = trials(NR, pairs, rng=rng, **kw)
            mdd.append(2.84 * np.sqrt(2) * max(np.std(est, ddof=1), np.mean(unc)) / 0.70 * 100)
        mdd = np.array(mdd)
        ax.errorbar(PAIRS, mdd, yerr=mdd / np.sqrt(2 * (NR - 1)), fmt="o-", color=col,
                    ms=3, lw=1.2, capsize=2, label=label)
        mac(f"res{tag}", f"{mdd[-1]:.1f}")
        mac(f"resSe{tag}", f"{mdd[-1] / np.sqrt(2 * (NR - 1)):.1f}")
        log(f"  {label}: " + ", ".join(f"{x:.1f}%" for x in mdd))
    ax.set_xscale("log", base=2); ax.set_yscale("log")
    ax.set_xticks(PAIRS); ax.set_xticklabels([str(p) for p in PAIRS])
    ax.set_yticks([3, 5, 10, 20, 50, 100]); ax.set_yticklabels(["3", "5", "10", "20", "50", "100"])
    ax.minorticks_off()
    ax.set_xlabel("run-pairs before and after the modification")
    ax.set_ylabel(r"minimum detectable $\Delta(C_dA)$ (%)")
    ax.legend(frameon=False, fontsize=7, ncol=2, loc="upper center",
              bbox_to_anchor=(0.5, -0.28))
    save(fig, "coast.pdf")

# ════════════════════════════════════════════════════════════════
# 8. AUDIT (pre-fix code) AND RANDOMISED TESTING (final code)
# ════════════════════════════════════════════════════════════════
pre = os.path.join(AUD, "prefix_results.json")
if os.path.isfile(pre):
    A = json.load(open(pre, encoding="utf-8"))
    mac("auditWebN", str(A["web_n"]))
    mac("auditWebMean", f"{A['web_mean']:+.1f}")
    mac("auditWebSd", f"{A['web_sd']:.1f}")
    mac("auditWebMax", f"{A['web_max']:+.1f}")
    mac("auditWebShare", f"{A['web_share_over5']:.0f}")
    mac("auditNexonPage", f"{A['web_nexon_all_page_pct']:.1f}")
    mac("auditNexonModel", f"{A['web_nexon_all_model_pct']:.1f}")
    mac("auditSpoilerN", f"{A['spoiler_n']:,}".replace(",", "{,}"))
    mac("auditSpoilerMin", f"{A['spoiler_min']:+.5f}")
    mac("auditSpoilerBig", f"{A['spoiler_2m']:.3f}")
    mac("auditFloorN", str(A["floor_n"]))
    mac("auditFloorPct", f"{A['floor_pct']:.1f}")
    mac("auditFloorSe", f"{A['floor_se']:.1f}")
    mac("auditSuvConf", f"{A['vision_suv_confident']}/{A['vision_suv_n']}")
    mac("auditShadowCd", f"{A['vision_shadow_cd']:.3f}")
    mac("auditCoastN", str(A["coast_n"]))
    mac("auditCoastBias", f"{A['coast_bias']:+.1f}")
    mac("auditCoastBiasSe", f"{A['coast_bias_se']:.1f}")
fz = os.path.join(AUD, "fuzz_results.json")
if os.path.isfile(fz):
    F = json.load(open(fz, encoding="utf-8"))
    n_in = F["n_by_range"]["in-range"]
    n_st = F["n_by_range"]["stretched"]
    mac("fuzzN", str(F["n"]))
    mac("fuzzNin", str(n_in))
    mac("fuzzNst", str(n_st))
    mac("fuzzSeed", str(F["seed"]))

    def count(rng_label, needle):
        return sum(v for k, v in F["by_range"][rng_label].items() if needle in k)

    for needle, name in (("EXCEPTION", "Exc"), ("negative", "Neg"), ("self-intersects", "Self")):
        mac(f"fz{name}Total", str(count("in-range", needle) + count("stretched", needle)))
    for rl, tag, n in (("in-range", "In", n_in), ("stretched", "St", n_st)):
        for needle, name in (("reduction", "Over"), ("production record", "Below"),
                             ("NOT flagged", "Unflagged"), ("Cpb pinned", "Clip"),
                             ("MESH", "Mesh"), ("FRONT half", "Front"), ("CLIFF", "Cliff"),
                             ("EXCEPTION", "Exc"), ("negative", "Neg"),
                             ("self-intersects", "Self")):
            c = count(rl, needle)
            mac(f"fz{name}{tag}", str(c))
            mac(f"fz{name}{tag}Pct", f"{c / n * 100:.1f}")

# ════════════════════════════════════════════════════════════════
# WRITE numbers.tex (keep Monte Carlo numbers on --quick)
# ════════════════════════════════════════════════════════════════
path = os.path.join(GEN, "numbers.tex")
old = {}
if os.path.isfile(path):
    for m in re.finditer(r"\\newcommand\{\\(\w+)\}\{(.*)\}", open(path, encoding="utf-8").read()):
        old[m.group(1)] = m.group(2)
if not QUICK:
    old = {}
old.update(MACROS)
if "swiftTwoPct" in old and "resTenCalm" in old:     # derived from two generated numbers
    old["resRatio"] = f"{float(old['swiftTwoPct']) / float(old['resTenCalm']):.1f}"
with open(path, "w", encoding="utf-8") as fh:
    fh.write("% Generated by paper/make_figures.py -- do not edit by hand.\n")
    for k in sorted(old):
        fh.write(f"\\newcommand{{\\{k}}}{{{old[k]}}}\n")
for stale in ("validation.pdf", "cycle.pdf"):
    p = os.path.join(FIG, stale)
    if os.path.isfile(p):
        os.remove(p)
log(f"wrote {len(old)} numbers; done")
