"""
Section-model inputs from the DrivAerML geometries.

DrivAerML (Ashton et al. 2024, arXiv:2408.11969, CC BY-SA 4.0) holds hybrid
RANS-LES simulations of 500 morphed DrivAer notchbacks. For each run this script
reads the surface geometry, renders an exact orthographic side silhouette,
reads the section model's template parameters from it (read_silhouette), and
solves the section model at the dataset's flow speed. It also records what the
paper's photo reader (core.vision.extract_shape) returns on the same
silhouette. It writes one JSON file per run with the recovered shape, the
drag budget and the quantities the five-constant refit needs.

    python paper/drivaerml/extract.py <drivaerml_dir> [--runs 1-100] [--workers 4]

<drivaerml_dir> holds run_<i>/drivaer_<i>.stl and run_<i>/force_mom_<i>.csv, as
downloaded from https://huggingface.co/datasets/neashton/drivaerml . The small
geo_ref_<i>.csv files (reference area) are fetched into the cache if missing.
"""

import argparse
import json
import os
import re
import sys
import time
import urllib.request
from multiprocessing import Pool

import numpy as np
from PIL import Image
from scipy import ndimage

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)

import core.panel_solver as ps                                    # noqa: E402
from core.panel_solver import ARCHETYPES, N_PANELS, solve         # noqa: E402
from core.vision import extract_shape                             # noqa: E402

HF = "https://huggingface.co/datasets/neashton/drivaerml/resolve/main"
CACHE = os.path.join(HERE, "cache")
OUT = os.path.join(HERE, "features")
MASKS = os.path.join(HERE, "masks")

V_DRIVAERML = 38.889          # m/s, the dataset's freestream speed
PX_PER_LENGTH = 1600          # silhouette resolution: pixels per car length

# Surfaces that are not part of the car: flux-measurement planes.
SKIP_PREFIX = ("CTRL_SURFACE",)
# Parts excluded from the body width: mirrors stand proud of the body side.
WIDTH_EXCLUDE = ("Mirrors",)

_VERTEX = re.compile(rb"vertex\s+(\S+)\s+(\S+)\s+(\S+)")
_SOLID = re.compile(rb"solid\s+(\S+)")


def parse_stl(path):
    """ASCII STL with several named solids -> {name: (n_tri, 3, 3) float32}."""
    with open(path, "rb") as fh:
        data = fh.read()
    parts = {}
    for chunk in data.split(b"endsolid"):
        m = _SOLID.search(chunk)
        if not m:
            continue
        name = m.group(1).decode()
        if name.startswith(SKIP_PREFIX):
            continue
        body = chunk[m.end():]
        # Keep only the numbers after each "vertex" keyword, then parse in C.
        lines = (b.lstrip() for b in body.split(b"\n"))
        nums = b" ".join(b[6:] for b in lines if b.startswith(b"vertex"))
        v = np.array(nums.split(), dtype=np.float32)
        if v.size % 9:
            raise ValueError(f"{path}: solid {name} has a partial triangle")
        parts[name] = v.reshape(-1, 3, 3)
    return parts


def side_silhouette(parts, px):
    """Orthographic side view (x to the right, z up) as a filled binary mask.

    Every triangle is splatted at its three vertices, its centroid and its
    edge midpoints. The mesh edges are a few millimetres long against a pixel
    of about 3 mm, so a 3-pixel closing and a hole fill give the silhouette.
    """
    tri = np.concatenate(list(parts.values()))
    pts = [tri[:, 0], tri[:, 1], tri[:, 2], tri.mean(axis=1),
           0.5 * (tri[:, 0] + tri[:, 1]), 0.5 * (tri[:, 1] + tri[:, 2]),
           0.5 * (tri[:, 2] + tri[:, 0])]
    p = np.concatenate(pts)
    x, z = p[:, 0], p[:, 2]
    pad = 20
    col = np.round((x - x.min()) / px).astype(int) + pad
    row = np.round((z.max() - z) / px).astype(int) + pad
    mask = np.zeros((row.max() + pad + 1, col.max() + pad + 1), bool)
    mask[row, col] = True
    disk = np.hypot(*np.mgrid[-3:4, -3:4]) <= 3
    mask = ndimage.binary_closing(mask, structure=disk)
    return ndimage.binary_fill_holes(mask)


def read_silhouette(mask):
    """Template parameters of the section model from an exact side silhouette.

    core.vision.extract_shape was validated only on silhouettes rendered from
    the model's own template. On a real body two of its readings fail:
      * its windscreen band (0.66-0.94 of the height, ahead of the roof) takes
        in the rising bonnet, and returned 16.8 degrees on DrivAerML run 1;
      * its tail height is the envelope over the last 1% of length, which on a
        real car is the rounded bumper below the rear face (0.43 on run 1).
    Here each parameter is read as the template defines it:
      * roof start and end: where the top envelope reaches 0.965 of the height
        (as in extract_shape);
      * windscreen angle: the template's windscreen runs from the bonnet end
        at (0.32, 0.62 H) to the roof start, so the angle is the one that puts
        the template's roof start where the real roof starts;
      * tail height: the highest point of the top envelope over the last 3% of
        length, the top of the rear face;
      * backlight angle: from the roof end to that tail point (as in
        extract_shape);
      * clearance and wheelbase: as in extract_shape.
    """
    from core.vision import clean_mask, _level_ground, _orient_nose_left, \
        _envelopes, _detect_wheels
    m = _orient_nose_left(_level_ground(clean_mask(mask)))
    xs, xn, y_top, y_bot, length_px = _envelopes(m)
    Hpx = float(y_top.max())
    Hn = Hpx / length_px
    roof = np.where(y_top >= 0.965 * Hpx)[0]
    roof_start, roof_end = float(xn[roof.min()]), float(xn[roof.max()])
    ws = float(np.degrees(np.arctan2(0.38 * Hn, max(roof_start - 0.32, 1e-3))))
    tail_y = float(y_top[xn >= 0.97].max())
    rw = float(np.degrees(np.arctan2(Hpx - tail_y, (1.0 - roof_end) * length_px)))
    centres, near = _detect_wheels(xn, y_bot, y_top, length_px)
    mid = (xn > centres[0] + 0.10) & (xn < centres[-1] - 0.10) & (~near)
    return dict(height_to_length=Hn, roof_start=roof_start, roof_end=roof_end,
                windshield_angle_deg=ws, rear_window_angle_deg=rw,
                trunk_height_norm=tail_y / Hpx,
                underbody_clearance_norm=float(np.median(y_bot[mid])) / Hpx,
                wheelbase_norm=float(centres[-1] - centres[0]),
                n_wheels=len(centres))


def fetch(url, dest):
    if not os.path.exists(dest):
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        urllib.request.urlretrieve(url, dest)
    return dest


def read_csv_row(path):
    with open(path) as fh:
        head = [h.strip() for h in fh.readline().split(",")]
        vals = [v.strip() for v in fh.readline().split(",")]
    return dict(zip(head, vals))


def v_ratio(Cp, pg, meta, sep):
    """V_sep/V_inf exactly as core.panel_solver.base_pressure computes it."""
    n_up = meta["n_upper"]
    x = pg["xc"][:n_up]
    lo, hi = ps.CPB_SAMPLE_X
    hi = min(hi, float(x[min(sep, n_up - 1)]))
    window = np.where((x >= lo) & (x <= max(hi, lo + 0.02)))[0]
    if window.size == 0:
        window = np.array([max(0, sep - 1)])
    Cp_ref = float(np.median(Cp[window]))
    return float(np.clip(np.sqrt(max(1.0 - Cp_ref, 0.0)), 1.0, 1.8))


def process(args):
    data_dir, i = args
    out = os.path.join(OUT, f"run_{i}.json")
    if os.path.exists(out):
        return i, "cached"
    stl = os.path.join(data_dir, f"run_{i}", f"drivaer_{i}.stl")
    if not os.path.exists(stl):
        return i, "no stl"
    t0 = time.time()
    parts = parse_stl(stl)

    allv = np.concatenate([p.reshape(-1, 3) for p in parts.values()])
    z_ground = float(allv[:, 2].min())
    L = float(allv[:, 0].max() - allv[:, 0].min())
    H = float(allv[:, 2].max() - z_ground)
    bodyv = np.concatenate([p.reshape(-1, 3) for n, p in parts.items()
                            if not n.startswith(WIDTH_EXCLUDE)])
    W = float(bodyv[:, 1].max() - bodyv[:, 1].min())
    # Plan-view taper as the section model defines it: body width at the base
    # (the last 3% of length) over the widest point. Recorded for diagnostics.
    x_tail = allv[:, 0].max() - 0.03 * L
    tail = bodyv[bodyv[:, 0] >= x_tail]
    taper = float((tail[:, 1].max() - tail[:, 1].min()) / W)

    mask = side_silhouette(parts, L / PX_PER_LENGTH)
    os.makedirs(MASKS, exist_ok=True)
    Image.fromarray((~mask * 255).astype(np.uint8)).save(os.path.join(MASKS, f"run_{i}.png"))
    shape = extract_shape(mask)           # the photo reader, recorded for comparison
    sil = read_silhouette(mask)

    ref = read_csv_row(fetch(f"{HF}/run_{i}/geo_ref_{i}.csv",
                             os.path.join(CACHE, "geo_ref", f"geo_ref_{i}.csv")))
    force = read_csv_row(os.path.join(data_dir, f"run_{i}", f"force_mom_{i}.csv"))
    A = float(ref["aRef"])
    cd_cfd = float(force["Cd"])

    # The DrivAer body is a notchback, so the sedan class supplies the
    # parameters a side view cannot measure. The grille is closed
    # (ClosedGrill*Insert solids), so there is no cooling flow.
    p = dict(ARCHETYPES["sedan"])
    p.update(length_m=L, height_m=H, width_m=W, frontal_area_m2=A,
             windshield_angle_deg=sil["windshield_angle_deg"],
             rear_window_angle_deg=sil["rear_window_angle_deg"],
             trunk_height_norm=sil["trunk_height_norm"],
             underbody_clearance_norm=sil["underbody_clearance_norm"],
             Cd_cooling=0.0, reference_Cd=cd_cfd, Cd_range=(cd_cfd, cd_cfd))
    r = solve(p, n_panels=N_PANELS, V_inf=V_DRIVAERML)

    # The quantities the five-constant refit needs (paper/make_figures.py).
    pg, meta, Cp, sep = r["pg"], r["meta"], r["Cp"], r["sep_idx"]
    wake = np.zeros(pg["n"], bool)
    wake[sep:meta["n_upper"] + meta["n_base"] - 1] = True
    nx = np.cos(pg["beta"])
    cl = p["underbody_clearance_norm"] * p["height_m"]
    feat = dict(
        a=float(-np.sum((Cp * nx * pg["ds"])[~wake])),
        b=float(np.sum((nx * pg["ds"])[wake])),
        g=L * W * p["plan_taper"] / A,
        x=v_ratio(Cp, pg, meta, sep) - 1.0,
        y=float(meta["base_height_ratio"]),
        u=float(r["Cf"] * L * W / A * (cl / ps.CLEARANCE_REF_M) ** 0.5),
        rest=float(r["Cd_friction"] + r["Cd_wheels"] + r["Cd_cooling"] + r["Cd_mirrors"]))

    rec = dict(
        run=i, cd_cfd=cd_cfd, cd_model=float(r["Cd"]), A=A, L=L, H=H, W=W,
        plan_taper_measured=taper, z_ground=z_ground, silhouette=sil,
        photo_reader=dict(height_to_length=shape.height_to_length,
                   windshield_angle_deg=shape.windshield_angle_deg,
                   rear_window_angle_deg=shape.rear_window_angle_deg,
                   trunk_height_norm=shape.trunk_height_norm,
                   underbody_clearance_norm=shape.underbody_clearance_norm,
                   wheelbase_norm=shape.wheelbase_norm,
                   archetype=shape.archetype, confident=bool(shape.confident),
                   notes=shape.notes),
        budget={k: float(r[k]) for k in ("Cd_pressure", "Cd_friction", "Cd_underbody",
                                         "Cd_wheels", "Cd_cooling", "Cd_mirrors")},
        Cpb=float(r["Cpb"]), sep_x=float(r["sep_x"]), feat=feat,
        seconds=round(time.time() - t0, 1))
    os.makedirs(OUT, exist_ok=True)
    with open(out, "w") as fh:
        json.dump(rec, fh, indent=1)
    return i, f"Cd model {r['Cd']:.3f} cfd {cd_cfd:.3f} ({rec['seconds']} s)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir")
    ap.add_argument("--runs", default="1-100")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.runs.split("-"))
    jobs = [(a.data_dir, i) for i in range(lo, hi + 1)]
    with Pool(a.workers) as pool:
        for i, msg in pool.imap_unordered(process, jobs):
            print(f"run {i}: {msg}", flush=True)


if __name__ == "__main__":
    main()
