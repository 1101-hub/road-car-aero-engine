"""
Tests of the section model against DrivAerML (hypotheses H1-H4).

    python paper/drivaerml/analyze.py

Reads paper/drivaerml/features/run_*.json (written by extract.py) and the
dataset's table of 16 morph parameters, and writes results.json and
results.txt next to this file.

H1  Absolute Cd. The five constants are fitted on a random half of the runs
    and the other half is predicted. Skill is 1 - MSE(model)/MSE(baseline),
    where the baseline predicts the mean Cd of the training half. H1 holds if
    the 95% bootstrap interval of the skill lies above 0.
H2  Ride height. The change in Cd per 10 mm of Vehicle_Ride_Height, from a
    linear regression on all 16 morph parameters, for the simulations and for
    the model. H2 holds if the model's coefficient lies inside the 95%
    interval of the simulations' coefficient.
H3  Other side-profile parameters that the reading measures. For each one
    whose simulated coefficient is significant (95% interval excludes 0), the
    model's coefficient has the same sign.
H4  Plan-view parameters, which a side profile cannot see. Cross-validated
    model residuals are regressed on them. H4 holds if the permutation
    p-value of that regression's R^2 is below 0.05.
"""

import glob
import json
import os
import sys
import urllib.request

import numpy as np
from scipy.optimize import least_squares
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.abspath(os.path.join(HERE, "..", "..")))
import core.panel_solver as ps                                    # noqa: E402

HF = "https://huggingface.co/datasets/neashton/drivaerml/resolve/main"
CACHE = os.path.join(HERE, "cache")
SEED = 2026
N_BOOT = 2000
N_SPLITS = 200
N_PERM = 2000

SIDE_SEEN = ["Vehicle_Length", "Vehicle_Height", "Windscreen_Angle",
             "Backlight_Angle", "Decklid_Height"]
PLAN_VIEW = ["Vehicle_Width", "Front_Planview", "Greenhouse_Tapering",
             "Rearend_tapering"]
RIDE = "Vehicle_Ride_Height"

TH0 = np.array([ps.K_3D, ps.CPB_C0, ps.CPB_C1, ps.CPB_C2, ps.K_ROUGH])
LB = np.array([0.30, 0.0, 0.0, 0.0, 1.0])       # the paper's bounds
UB = np.array([0.50, 0.4, 0.6, 0.5, 6.0])
NAMES_TH = ["K_3D", "C0", "C1", "C2", "K_R"]

LOG = []


def log(msg=""):
    print(msg, flush=True)
    LOG.append(msg)


def fetch(name):
    dest = os.path.join(CACHE, name)
    if not os.path.exists(dest):
        os.makedirs(CACHE, exist_ok=True)
        urllib.request.urlretrieve(f"{HF}/{name}", dest)
    return dest


# ── data ─────────────────────────────────────────────────────────────────────
recs = {}
for f in glob.glob(os.path.join(HERE, "features", "run_*.json")):
    r = json.load(open(f))
    recs[r["run"]] = r
geo = np.genfromtxt(fetch("geo_parameters_all.csv"), delimiter=",", names=True,
                    autostrip=True)
PARAMS = list(geo.dtype.names[1:])
geo_by_run = {int(row[0]): np.array([row[n] for n in PARAMS], float) for row in geo}
allf = np.genfromtxt(fetch("force_mom_all.csv"), delimiter=",", names=True)
cd_all = {int(r): float(c) for r, c in zip(allf["run"], allf["cd"])}

runs = np.array(sorted(r for r in recs if r in geo_by_run))
y = np.array([recs[r]["cd_cfd"] for r in runs])
assert max(abs(y[i] - cd_all[r]) for i, r in enumerate(runs)) < 1e-6, \
    "per-run force files disagree with force_mom_all.csv"
X = np.array([geo_by_run[r] for r in runs])
F = {k: np.array([recs[r]["feat"][k] for r in runs]) for k in "abgxyu"}
F["rest"] = np.array([recs[r]["feat"]["rest"] for r in runs])
n = len(runs)
col = {p: i for i, p in enumerate(PARAMS)}


def model(th, idx):
    K3D, C0, C1, C2, KR = th
    cpb = -np.clip(C0 + C1 * F["x"][idx] + C2 * F["y"][idx], 0.12, 0.42)
    return (K3D * (F["a"][idx] - cpb * F["b"][idx]) * F["g"][idx]
            + KR * F["u"][idx] + F["rest"][idx])


def fit(idx):
    f = least_squares(lambda th: (model(th, idx) - y[idx]) / y[idx], TH0,
                      bounds=(LB, UB))
    return f.x


allidx = np.arange(n)
cd_default = np.array([recs[r]["cd_model"] for r in runs])
assert np.max(np.abs(model(TH0, allidx) - cd_default)) < 1e-9, \
    "refit features do not reproduce the solver"

log(f"DrivAerML runs analysed: {n} (runs {runs.min()}-{runs.max()})")
log(f"CFD Cd: mean {y.mean():.4f}, SD {y.std(ddof=1):.4f}, "
    f"range {y.min():.4f}-{y.max():.4f}")
log(f"Model Cd with the paper's constants: mean {cd_default.mean():.4f}, "
    f"RMS relative error {np.sqrt(np.mean(((cd_default - y) / y) ** 2)) * 100:.1f}%")
pr = [recs[r]["photo_reader"] for r in runs]
log(f"Photo reader (core.vision) on the same silhouettes: "
    f"{sum(p['confident'] for p in pr)}/{n} confident; windscreen "
    f"{np.median([p['windshield_angle_deg'] for p in pr]):.1f} deg median, tail "
    f"{np.median([p['trunk_height_norm'] for p in pr]):.2f} median")
sil = [recs[r]["silhouette"] for r in runs]
log(f"Template reading: windscreen {np.median([s['windshield_angle_deg'] for s in sil]):.1f} "
    f"deg median, tail {np.median([s['trunk_height_norm'] for s in sil]):.2f} median, "
    f"two wheels found in {sum(s['n_wheels'] >= 2 for s in sil)}/{n}")
th_all = fit(allidx)
log("Constants fitted on all runs: " + ", ".join(
    f"{nm} {v:.4f}{' (at bound)' if min(v - lo, hi - v) < 1e-3 * (hi - lo) else ''}"
    for nm, v, lo, hi in zip(NAMES_TH, th_all, LB, UB)))
OUT = dict(n=n, runs=runs.tolist(), cd_mean=y.mean(), cd_sd=y.std(ddof=1),
           th_all=th_all.tolist())

# ── H1: held-out absolute Cd ─────────────────────────────────────────────────
rng = np.random.default_rng(SEED)


def split(rng):
    p = rng.permutation(n)
    return p[: n // 2], p[n // 2:]


def ridge():
    return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 25)))


def gbt():
    return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05,
                                         max_leaf_nodes=15, min_samples_leaf=5,
                                         random_state=0)


# Exploratory comparator, added after the hypotheses were set: a linear fit on
# the physics model's own inputs (the silhouette readings and dimensions), so
# that statistics and physics see the same information.
SIL_KEYS = ["height_to_length", "windshield_angle_deg", "rear_window_angle_deg",
            "trunk_height_norm", "underbody_clearance_norm"]
XS = np.array([[recs[r]["silhouette"][k] for k in SIL_KEYS]
               + [recs[r]["L"], recs[r]["W"], recs[r]["A"]] for r in runs])


def predictions(tr, te):
    th = fit(tr)
    return {"model": model(th, te),
            "mean": np.full(len(te), y[tr].mean()),
            "ridge": ridge().fit(X[tr], y[tr]).predict(X[te]),
            "gbt": gbt().fit(X[tr], y[tr]).predict(X[te]),
            "ridge_sil": ridge().fit(XS[tr], y[tr]).predict(XS[te])}


def skill(p, base, t):
    return 1 - np.mean((p - t) ** 2) / np.mean((base - t) ** 2)


tr, te = split(rng)
P = predictions(tr, te)
t = y[te]
KEYS = ("model", "ridge", "gbt", "ridge_sil")
boot = np.empty((N_BOOT, len(KEYS)))
for b in range(N_BOOT):
    i = rng.integers(0, len(te), len(te))
    boot[b] = [skill(P[k][i], P["mean"][i], t[i]) for k in KEYS]
lo, hi = np.percentile(boot, [2.5, 97.5], axis=0)
log()
log(f"H1  primary split (seed {SEED}): {len(tr)} train, {len(te)} test")
h1 = {}
for j, k in enumerate(KEYS):
    s = skill(P[k], P["mean"], t)
    rmse = np.sqrt(np.mean(((P[k] - t) / t) ** 2)) * 100
    h1[k] = dict(skill=s, lo=lo[j], hi=hi[j], rms_rel=rmse)
    log(f"    {k:9s} skill {s:+.3f} [95% {lo[j]:+.3f}, {hi[j]:+.3f}]   "
        f"RMS relative error {rmse:.2f}%")
log(f"    mean   RMS relative error {np.sqrt(np.mean(((P['mean'] - t) / t) ** 2)) * 100:.2f}%")
log(f"    H1 {'SUPPORTED' if lo[0] > 0 else 'NOT SUPPORTED'}: model skill interval "
    f"{'above' if lo[0] > 0 else 'not above'} 0")
rep = {k: [] for k in KEYS}
rs = np.random.default_rng(SEED + 1)
for _ in range(N_SPLITS):
    a, b = split(rs)
    Q = predictions(a, b)
    for k in rep:
        rep[k].append(skill(Q[k], Q["mean"], y[b]))
for k in rep:
    q = np.percentile(rep[k], [2.5, 50, 97.5])
    log(f"    {N_SPLITS} random splits, {k:9s} skill median {q[1]:+.3f} "
        f"[2.5-97.5%: {q[0]:+.3f}, {q[2]:+.3f}]")
    h1[k]["splits"] = q.tolist()
OUT["H1"] = h1


# ── H2 and H3: sensitivities by regression on the 16 morph parameters ────────
def coefs(target, idx):
    A = np.c_[np.ones(len(idx)), X[idx]]
    return np.linalg.lstsq(A, target, rcond=None)[0][1:]


pred_all = model(th_all, allidx)
c_cfd = coefs(y, allidx)
c_mod = coefs(pred_all, allidx)
bc, bm = np.empty((N_BOOT, len(PARAMS))), np.empty((N_BOOT, len(PARAMS)))
rb = np.random.default_rng(SEED + 2)
for b in range(N_BOOT):
    i = rb.integers(0, n, n)
    bc[b] = coefs(y[i], i)
    bm[b] = coefs(model(fit(i), i), i)
ci_c = np.percentile(bc, [2.5, 97.5], axis=0)
ci_m = np.percentile(bm, [2.5, 97.5], axis=0)
log()
log("Sensitivities: change in Cd per unit of each morph parameter, x1000 "
    "(regression on all 16 parameters; 95% bootstrap intervals)")
log(f"    {'parameter':22s} {'CFD':>24s} {'model':>24s}")
sens = {}
for p in PARAMS:
    j = col[p]
    sens[p] = dict(cfd=c_cfd[j], cfd_ci=ci_c[:, j].tolist(),
                   model=c_mod[j], model_ci=ci_m[:, j].tolist())
    tag = "  (side, measured)" if p in SIDE_SEEN else "  (plan view)" if p in PLAN_VIEW \
        else "  (ride height)" if p == RIDE else ""
    log(f"    {p:22s} {c_cfd[j]*1e3:+7.3f} [{ci_c[0, j]*1e3:+7.3f},{ci_c[1, j]*1e3:+7.3f}]"
        f" {c_mod[j]*1e3:+7.3f} [{ci_m[0, j]*1e3:+7.3f},{ci_m[1, j]*1e3:+7.3f}]{tag}")
OUT["sensitivities"] = sens

j = col[RIDE]
inside = ci_c[0, j] <= c_mod[j] <= ci_c[1, j]
same = np.sign(c_mod[j]) == np.sign(c_cfd[j])
log()
log(f"H2  ride height, change in Cd per 10 mm: CFD {c_cfd[j]*10:+.4f} "
    f"[{ci_c[0, j]*10:+.4f}, {ci_c[1, j]*10:+.4f}], model {c_mod[j]*10:+.4f} "
    f"[{ci_m[0, j]*10:+.4f}, {ci_m[1, j]*10:+.4f}], ratio model/CFD "
    f"{c_mod[j]/c_cfd[j]:.2f}")
log("    H2 " + ("SUPPORTED" if inside else
                 "NOT SUPPORTED: same sign, wrong size" if same else
                 "NOT SUPPORTED: opposite sign"))
OUT["H2"] = dict(cfd=c_cfd[j] * 10, model=c_mod[j] * 10, inside=bool(inside),
                 same_sign=bool(same))

log()
log("H3  side-profile parameters the reading measures:")
h3 = {}
for p in SIDE_SEEN:
    k = col[p]
    sig = ci_c[0, k] > 0 or ci_c[1, k] < 0
    agree = np.sign(c_mod[k]) == np.sign(c_cfd[k])
    h3[p] = dict(significant=bool(sig), same_sign=bool(agree))
    log(f"    {p:18s} CFD {'significant' if sig else 'not significant':15s} "
        f"sign {'agrees' if agree else 'DISAGREES'}")
tested = [p for p in SIDE_SEEN if h3[p]["significant"]]
ok = all(h3[p]["same_sign"] for p in tested)
verdict = ("NOT TESTABLE: no parameter has a significant simulated effect "
           f"with {n} runs" if not tested else "SUPPORTED" if ok else "NOT SUPPORTED")
log(f"    H3 {verdict} ({sum(h3[p]['same_sign'] for p in tested)}/{len(tested)} "
    f"significant parameters agree in sign)")
OUT["H3"] = h3

# ── H4: cross-validated residuals against the plan-view parameters ───────────
K = 10
fold = np.random.default_rng(SEED + 3).permutation(n) % K
cv_pred = np.empty(n)
for k in range(K):
    tr_, te_ = np.where(fold != k)[0], np.where(fold == k)[0]
    cv_pred[te_] = model(fit(tr_), te_)
res = y - cv_pred
Z = np.c_[np.ones(n), X[:, [col[p] for p in PLAN_VIEW]]]


def r2(target):
    b = np.linalg.lstsq(Z, target, rcond=None)[0]
    return 1 - np.sum((target - Z @ b) ** 2) / np.sum((target - target.mean()) ** 2)


r2_obs = r2(res)
rp = np.random.default_rng(SEED + 4)
perm = np.array([r2(rp.permutation(res)) for _ in range(N_PERM)])
pval = (1 + np.sum(perm >= r2_obs)) / (1 + N_PERM)
log()
log(f"H4  {K}-fold cross-validated residuals: RMS relative error "
    f"{np.sqrt(np.mean((res / y) ** 2)) * 100:.2f}%; R^2 of residuals on the "
    f"{len(PLAN_VIEW)} plan-view parameters {r2_obs:.3f}, permutation p = {pval:.4f}")
log(f"    H4 {'SUPPORTED' if pval < 0.05 else 'NOT SUPPORTED'}")
OUT["H4"] = dict(r2=r2_obs, p=pval, cv_rms_rel=float(np.sqrt(np.mean((res / y) ** 2))))


# ── Diagnostics (exploratory, added after the hypothesis results) ────────────
log()
log("Diagnostics (exploratory)")
K3D, C0, C1, C2, KR = th_all
raw = C0 + C1 * F["x"] + C2 * F["y"]
log(f"    base pressure at its clip (-0.42) with the fitted constants: "
    f"{np.mean(raw >= 0.42) * 100:.0f}% of runs; with the paper's constants: "
    f"{np.mean(TH0[1] + TH0[2] * F['x'] + TH0[3] * F['y'] >= 0.42) * 100:.0f}%")
cpb = -np.clip(raw, 0.12, 0.42)
comp = {"pressure": K3D * (F["a"] - cpb * F["b"]) * F["g"], "underbody": KR * F["u"],
        "friction, wheels, mirrors": F["rest"]}
for k, v in comp.items():
    log(f"    {k:26s} SD across runs {v.std(ddof=1):.4f}, correlation with CFD "
        f"{np.corrcoef(v, y)[0, 1]:+.2f}")
log(f"    separation x/L: median {np.median([recs[r]['sep_x'] for r in runs]):.3f}, "
    f"range {min(recs[r]['sep_x'] for r in runs):.3f}-{max(recs[r]['sep_x'] for r in runs):.3f}")
for m, s in [("Backlight_Angle", "rear_window_angle_deg"),
             ("Windscreen_Angle", "windshield_angle_deg"),
             ("Decklid_Height", "trunk_height_norm"), (RIDE, "underbody_clearance_norm"),
             ("Vehicle_Height", "height_to_length")]:
    rr = np.corrcoef(X[:, col[m]], [recs[r]["silhouette"][s] for r in runs])[0, 1]
    log(f"    reading {s:26s} vs morph {m:20s} r = {rr:+.2f}")


def model_free(th, idx):
    K3D_, C0_, C1_, C2_, KR_ = th
    c = -(C0_ + C1_ * F["x"][idx] + C2_ * F["y"][idx])
    return K3D_ * (F["a"][idx] - c * F["b"][idx]) * F["g"][idx] + KR_ * F["u"][idx] + F["rest"][idx]


for label, lb, ub in [("no clip, the paper's bounds", LB, UB),
                      ("no clip, wide bounds", [0.05, -1, -2, -2, 0], [2, 2, 3, 3, 20])]:
    rs, sk = np.random.default_rng(SEED + 5), []
    for _ in range(N_SPLITS):
        a, b = split(rs)
        th = least_squares(lambda t: (model_free(t, a) - y[a]) / y[a], TH0,
                           bounds=(lb, ub)).x
        sk.append(skill(model_free(th, b), np.full(len(b), y[a].mean()), y[b]))
    q = np.percentile(sk, [2.5, 50, 97.5])
    log(f"    refit {label:28s} skill median {q[1]:+.3f} [2.5-97.5%: {q[0]:+.3f}, {q[2]:+.3f}]")


def clean(o):
    if isinstance(o, dict):
        return {k: clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return o


with open(os.path.join(HERE, "results.json"), "w") as fh:
    json.dump(clean(OUT), fh, indent=1)
with open(os.path.join(HERE, "results.txt"), "w", encoding="utf-8") as fh:
    fh.write("\n".join(LOG) + "\n")
