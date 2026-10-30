"""
Surface geometry (STL) for the CFD validation case: the NASA Dryden test van.

Saltzman & Meyer, NASA TM X-56023 (1974), coast-down tests at full scale:
  * box 200 in long, 80 in wide, 63.5 in tall, its floor 17 in above the
    road (Figure 7), on a carrier van with exposed wheels and underbody;
  * configuration A: all corners square;
  * configuration B: the four vertical corners rounded to 16 in (r/w = 0.2),
    horizontal corners square;
  * aerodynamic Cd on the 35.3 ft^2 box cross-section: 1.13 (A), 0.68 (B),
    a 40% reduction (NASA TP-1999-206574, Table 1).

Not given in the report, and assumed here: wheel diameter 0.70 m and width
0.20 m, wheel centres 1.0 m and 4.0 m behind the nose, outer wheel faces
0.05 m inside the box sides, and a flat box floor in place of the carrier
van's exposed chassis. The validation target is therefore the CHANGE in drag
from A to B, which these assumptions affect far less than the absolute value.

Coordinates: x downstream from the nose, y to the left, z up from the road.
Only the half y >= 0 is written, for a half model with a symmetry plane.

    python bus/cfd/geometry.py
"""

import os

import numpy as np

IN = 0.0254
L, W, H_BOX, Z_FLOOR = 200 * IN, 80 * IN, 63.5 * IN, 17 * IN
R_B = 16 * IN
WHEEL_D, WHEEL_W = 0.70, 0.20
WHEEL_X = (1.0, 4.0)
WHEEL_Y_OUT = W / 2 - 0.05

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "geometry")


def plan_outline(r, n_arc=48):
    """Half plan-view outline (y >= 0) of the box, nose at x = 0, as a polyline
    running from (0, 0) round the left side to (L, 0). Corner radius r."""
    pts = [(0.0, 0.0)]
    if r <= 0:
        pts += [(0.0, W / 2), (L, W / 2)]
    else:
        t = np.linspace(np.pi, np.pi / 2, n_arc)            # front-left corner
        pts += [(r + r * np.cos(a), W / 2 - r + r * np.sin(a)) for a in t]
        t = np.linspace(np.pi / 2, 0.0, n_arc)              # rear-left corner
        pts += [(L - r + r * np.cos(a), W / 2 - r + r * np.sin(a)) for a in t]
    pts.append((L, 0.0))
    return np.array(pts)


def extrude(outline, z0, z1):
    """Closed half-body: the outline extruded from z0 to z1, plus caps and the
    open face on y = 0 left open (it lies on the symmetry plane)."""
    tris = []
    n = len(outline)
    for i in range(n - 1):
        a, b = outline[i], outline[i + 1]
        p = [(*a, z0), (*b, z0), (*b, z1), (*a, z1)]
        tris += [(p[0], p[1], p[2]), (p[0], p[2], p[3])]
    c = outline.mean(axis=0)                               # caps: fan from inside,
    closed = np.vstack([outline, outline[:1]])             # round the whole loop
    for i in range(n):
        a, b = closed[i], closed[i + 1]
        tris.append(((*c, z1), (*a, z1), (*b, z1)))
        tris.append(((*c, z0), (*b, z0), (*a, z0)))
    # The outline's last edge (L,0)->(0,0) lies on y = 0: close it as well, so
    # the surface is watertight for snappyHexMesh; it coincides with the
    # symmetry plane and is cut away by it.
    a, b = outline[-1], outline[0]
    p = [(*a, z0), (*b, z0), (*b, z1), (*a, z1)]
    tris += [(p[0], p[1], p[2]), (p[0], p[2], p[3])]
    return tris


def wheel(xc, y_out, n=64):
    """The van's wheel: see wheel_cylinder."""
    return wheel_cylinder(xc, y_out - WHEEL_W, y_out, WHEEL_D / 2, n)


def wheel_cylinder(xc, y0, y1, r, n=64):
    """Closed cylinder, axis along y from y0 to y1, radius r, standing on the
    road (its lowest point 5 mm into the road so the contact is not a knife
    edge)."""
    zc = r - 0.005
    t = np.linspace(0, 2 * np.pi, n + 1)
    ring = np.c_[xc + r * np.cos(t), zc + r * np.sin(t)]
    tris = []
    for i in range(n):
        (xa, za), (xb, zb) = ring[i], ring[i + 1]
        tris += [((xa, y0, za), (xb, y0, zb), (xb, y1, zb)),
                 ((xa, y0, za), (xb, y1, zb), (xa, y1, za))]
        tris.append(((xc, y1, zc), (xa, y1, za), (xb, y1, zb)))
        tris.append(((xc, y0, zc), (xb, y0, zb), (xa, y0, za)))
    return tris


def orient_outward(tris):
    """Flip triangles whose normal points towards the body's centroid."""
    P = np.array(tris, float)
    c = P.reshape(-1, 3).mean(axis=0)
    nrm = np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])
    flip = np.einsum("ij,ij->i", nrm, P.mean(axis=1) - c) < 0
    P[flip] = P[flip][:, [0, 2, 1]]
    return P


def write_stl(path, solids):
    with open(path, "w") as fh:
        for name, P in solids.items():
            fh.write(f"solid {name}\n")
            for t in P:
                nrm = np.cross(t[1] - t[0], t[2] - t[0])
                nrm = nrm / (np.linalg.norm(nrm) or 1.0)
                fh.write(f" facet normal {nrm[0]:.6e} {nrm[1]:.6e} {nrm[2]:.6e}\n  outer loop\n")
                for v in t:
                    fh.write(f"   vertex {v[0]:.6e} {v[1]:.6e} {v[2]:.6e}\n")
                fh.write("  endloop\n endfacet\n")
            fh.write(f"endsolid {name}\n")


def volume(P):
    return float(np.sum(np.einsum("ij,ij->i", P[:, 0], np.cross(P[:, 1], P[:, 2]))) / 6.0)


def main():
    os.makedirs(OUT, exist_ok=True)
    # One solid per wheel, so each can be given its own axis of rotation.
    wheels = {name: orient_outward(wheel(xc, WHEEL_Y_OUT))
              for name, xc in zip(("wheel_front", "wheel_rear"), WHEEL_X)}
    for tag, r in (("A_square", 0.0), ("B_rounded", R_B)):
        body = orient_outward(extrude(plan_outline(r), Z_FLOOR, Z_FLOOR + H_BOX))
        write_stl(os.path.join(OUT, f"van_{tag}.stl"), {"body": body, **wheels})
        v_exact = (L * W / 2 - (4 - np.pi) * r ** 2 / 2) * H_BOX
        print(f"van_{tag}: {len(body)} body triangles; "
              f"half-body volume {volume(body):.4f} m^3 (exact {v_exact:.4f})")
    print(f"Reference area (box cross-section, full model): {W * H_BOX:.4f} m^2 "
          f"(NASA: 35.3 ft^2 = {35.3 * 0.09290304:.4f} m^2)")


if __name__ == "__main__":
    main()
