"""
Surface geometry (STL) of a KSRTC Ashwamedha Classic for the front-rounding
sweep. Half model (y >= 0) for a symmetry plane.

Body: a box from the front face (x = 0) to the rear (x = L), with its two
vertical front corners and its roof-front edge rounded to the same radius r.
The rounded body is the intersection of a plan-view rounded rectangle
(vertical corners) and a side-view rounded rectangle (roof-front edge). Where
the two roundings meet, the surface follows their intersection curve. The
rear, the roof-side edges and the bottom-front edge are square.

Dimensions (bus/data/ksrtc_bus_geometry.json):
  length 10.934 m, width 2.600 m, front overhang 2.400 m, wheelbase 5.334 m
  (Ashok Leyland Viking specification); height 3.420 m (coachbuildersindia);
  tyres 10 R 20, taken as 1.05 m in diameter.
Assumed, not published: the body skirt 0.40 m above the road (a sensitivity
case varies it), a flat floor, no wheel arches, no mirrors, front tyre 0.28 m
wide, rear dual tyres as one 0.60 m wide wheel.

    python bus/cfd/bus_geometry.py 0.15            # radius in metres
    python bus/cfd/bus_geometry.py 0.15 --skirt 0.30
"""

import argparse
import os
import sys
from collections import Counter

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from geometry import orient_outward, write_stl, volume, wheel_cylinder  # noqa: E402

L, W, H = 10.934, 2.600, 3.420
FRONT_OVERHANG, WHEELBASE = 2.400, 5.334
SKIRT = 0.40
TYRE_D = 1.05
FRONT_TYRE = (0.86, 1.14)        # y range of the front tyre (inner, outer face)
REAR_DUAL = (0.62, 1.22)         # y range of the rear dual tyres as one wheel
AXLES = (FRONT_OVERHANG, FRONT_OVERHANG + WHEELBASE)

OUT = os.path.join(HERE, "geometry")


def quad_grid(P):
    """Triangles of a structured (n, m, 3) point grid."""
    tris = []
    n, m = P.shape[:2]
    for i in range(n - 1):
        for j in range(m - 1):
            a, b, c, d = P[i, j], P[i + 1, j], P[i + 1, j + 1], P[i, j + 1]
            tris += [(a, b, c), (a, c, d)]
    return tris


def fan(loop, centre):
    """Triangles fanning a closed convex loop of points from an inside point."""
    return [(centre, loop[i], loop[(i + 1) % len(loop)]) for i in range(len(loop))]


def body(r, zb, n_arc=24, ns=26, nt=60, nx=110):
    """Watertight half body with front rounding radius r (m). Neighbouring
    patches share their edge points exactly, so the surface is closed."""
    zt = H
    s = np.linspace(0, 1, ns + 1)                 # across the half width
    t = np.linspace(0, 1, nt + 1)                 # up the height
    phi = np.linspace(0, np.pi / 2, n_arc + 1)    # round each rounding
    X = np.linspace(r, L, nx + 1)                 # along the body behind the rounding
    y0, z0 = W / 2 - r, zt - r                    # where the roundings start
    tris = []

    # front face, x = 0
    tris += quad_grid(np.array([[(0.0, ss * y0, zb + tt * (z0 - zb)) for tt in t] for ss in s]))
    if r > 0:
        # vertical front corner (plan-view rounding), up to the intersection curve
        tris += quad_grid(np.array([[(r - r * np.cos(f), y0 + r * np.sin(f),
                                      zb + tt * (z0 + r * np.sin(f) - zb)) for tt in t] for f in phi]))
        # roof-front edge (side-view rounding), out to the intersection curve
        tris += quad_grid(np.array([[(r - r * np.cos(f), ss * (y0 + r * np.sin(f)),
                                      z0 + r * np.sin(f)) for ss in s] for f in phi]))
    # side y = W/2, roof z = zt, rear x = L
    tris += quad_grid(np.array([[(x, W / 2, zb + tt * (zt - zb)) for tt in t] for x in X]))
    tris += quad_grid(np.array([[(x, ss * W / 2, zt) for ss in s] for x in X]))
    tris += quad_grid(np.array([[(L, ss * W / 2, zb + tt * (zt - zb)) for tt in t] for ss in s]))

    # back along the symmetry line from x = L towards the nose; when r = 0 the
    # last of these points is the nose itself, which the loops already hold
    along = [x for x in X[::-1][1:] if x > 0]

    # floor z = zb: the plan outline, fanned from inside
    floor = ([(0.0, ss * y0, zb) for ss in s]
             + ([(r - r * np.cos(f), y0 + r * np.sin(f), zb) for f in phi[1:]] if r > 0 else [])
             + [(x, W / 2, zb) for x in X[1:]]
             + [(L, ss * W / 2, zb) for ss in s[::-1][1:]]
             + [(x, 0.0, zb) for x in along])
    tris += fan(floor, (L / 2, W / 4, zb))

    # symmetry face y = 0: the side outline, fanned from inside
    sym = ([(0.0, 0.0, zb + tt * (z0 - zb)) for tt in t]
           + ([(r - r * np.cos(f), 0.0, z0 + r * np.sin(f)) for f in phi[1:]] if r > 0 else [])
           + [(x, 0.0, zt) for x in X[1:]]
           + [(L, 0.0, zb + tt * (zt - zb)) for tt in t[::-1][1:]]
           + [(x, 0.0, zb) for x in along])
    tris += fan(sym, (L / 2, 0.0, (zb + zt) / 2))
    return np.array(tris, float)


def wheels():
    out = {}
    for name, xc, (y_in, y_out) in (("wheel_front", AXLES[0], FRONT_TYRE),
                                    ("wheel_rear", AXLES[1], REAR_DUAL)):
        out[name] = orient_outward(wheel_cylinder(xc, y_in, y_out, TYRE_D / 2))
    return out


def open_edges(P):
    e = Counter()
    for tri in np.round(P, 7):
        for i in range(3):
            a, b = tuple(tri[i]), tuple(tri[(i + 1) % 3])
            e[(a, b) if a < b else (b, a)] += 1
    return sum(1 for c in e.values() if c != 2)


def exact_half_volume(r, zb):
    """Box minus the two roundings plus the corner piece both remove.
    Each rounding removes (1 - pi/4) r^2 per unit length. The corner piece, the
    region outside both quarter-circles over the r x r x r cube at the corner,
    has volume (1 - 2(pi/4) + 2/3) r^3 (the two quarter-cylinders of radius r
    with perpendicular axes overlap in a volume of (2/3) r^3 inside that cube)."""
    k = 1 - np.pi / 4
    v_box = L * (W / 2) * (H - zb)
    return v_box - k * r ** 2 * (H - zb) - k * r ** 2 * (W / 2) + (1 - np.pi / 2 + 2 / 3) * r ** 3


def build(r, zb=SKIRT, tag=None):
    os.makedirs(OUT, exist_ok=True)
    B = orient_outward(body(r, zb))
    tag = tag or f"bus_r{round(r * 100):02d}_skirt{round(zb * 100)}"
    path = os.path.join(OUT, f"{tag}.stl")
    write_stl(path, {"body": B, **wheels()})
    print(f"{tag}: {len(B)} body triangles, open edges {open_edges(B)}, "
          f"half volume {volume(B):.4f} m^3 (exact {exact_half_volume(r, zb):.4f})")
    return path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("radius", type=float)
    ap.add_argument("--skirt", type=float, default=SKIRT)
    a = ap.parse_args()
    build(a.radius, a.skirt)
