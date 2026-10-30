"""
Write an OpenFOAM case for the KSRTC Ashwamedha Classic front-rounding sweep.

The solver set-up is the one validated against the NASA test van (make_case.py:
steady k-omega SST with wall functions, half model with a symmetry plane,
moving ground, rotating wheels, 4 prism layers). What changes is the body, its
size, the speed and where the mesh is refined:
  * speed 75 km/h (20.83 m/s), a cruise speed on the expressway;
  * reference area W x (H - skirt), the box cross-section, as for the van;
  * the domain and the refinement boxes scale with the bus;
  * an extra box keeps 1/32 of the background cell size around the front, where
    the corners are rounded and the flow may separate.

    python bus/cfd/make_bus_case.py 0.15 coarse            # radius 0.15 m
    python bus/cfd/make_bus_case.py 0.15 coarse --skirt 0.30
"""

import argparse
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import bus_geometry as B                                            # noqa: E402
from make_case import foam, NU, LEVELS, N_PROCS, N_ITER           # noqa: E402

U_INF = 75 / 3.6
TURB_I, TURB_L = 0.01, 1.0
K_IN = 1.5 * (TURB_I * U_INF) ** 2
OMEGA_IN = math.sqrt(K_IN) / (0.09 ** 0.25 * TURB_L)
WHEEL_R = B.TYRE_D / 2 - 0.005           # axle height = rolling radius


def write_case(r, level, skirt=B.SKIRT):
    h0 = LEVELS[level]
    tag = f"bus_r{round(r * 100):02d}_skirt{round(skirt * 100)}"
    case = os.path.join(HERE, "runs", f"{tag}_{level}")
    if os.path.exists(case):
        raise SystemExit(f"{case} exists; delete it by hand to rebuild (it may hold results)")
    stl = B.build(r, skirt)
    os.makedirs(os.path.join(case, "constant", "triSurface"))
    shutil.copy(stl, os.path.join(case, "constant", "triSurface", "bus.stl"))
    a_ref_half = (B.W / 2) * (B.H - skirt)

    # ── background mesh ────────────────────────────────────────────────────────
    x0, nx = -4 * B.L, math.ceil(14 * B.L / h0)
    ny, nz = math.ceil(16.0 / h0), math.ceil(18.0 / h0)
    x1, y1, z1 = x0 + nx * h0, ny * h0, nz * h0
    foam(os.path.join(case, "system", "blockMeshDict"), "blockMeshDict", f"""
vertices
(
    ({x0} 0 0) ({x1} 0 0) ({x1} {y1} 0) ({x0} {y1} 0)
    ({x0} 0 {z1}) ({x1} 0 {z1}) ({x1} {y1} {z1}) ({x0} {y1} {z1})
);
blocks ( hex (0 1 2 3 4 5 6 7) ({nx} {ny} {nz}) simpleGrading (1 1 1) );
edges ();
boundary
(
    inlet    {{ type patch;         faces ((0 4 7 3)); }}
    outlet   {{ type patch;         faces ((1 2 6 5)); }}
    ground   {{ type wall;          faces ((0 3 2 1)); }}
    top      {{ type patch;         faces ((4 5 6 7)); }}
    side     {{ type patch;         faces ((3 7 6 2)); }}
    symPlane {{ type symmetryPlane; faces ((0 1 5 4)); }}
);
""")

    foam(os.path.join(case, "system", "surfaceFeatureExtractDict"), "surfaceFeatureExtractDict", """
bus.stl
{
    extractionMethod    extractFromSurface;
    includedAngle       150;
    subsetFeatures { nonManifoldEdges no; openEdges yes; }
    writeObj            no;
}
""")

    boxes = [  # (name, min, max, level): the van's boxes scaled to the bus
        ("box1", (-6.0, 0, 0), (45.0, 6.0, 7.0), 2),
        ("box2", (-3.0, 0, 0), (28.0, 3.2, 5.0), 3),
        ("box3", (-1.2, 0, 0), (15.0, 1.9, 4.0), 4),
        ("front", (-0.3, 0, 0), (1.5, 1.6, 3.7), 5),
    ]
    geo = "\n".join(f"    {n} {{ type searchableBox; min ({a[0]} {a[1]} {a[2]}); "
                    f"max ({b[0]} {b[1]} {b[2]}); }}" for n, a, b, _ in boxes)
    regions = "\n".join(f"        {n} {{ mode inside; levels ((1E15 {lv})); }}"
                        for n, _, _, lv in boxes)
    foam(os.path.join(case, "system", "snappyHexMeshDict"), "snappyHexMeshDict", f"""
castellatedMesh true;
snap            true;
addLayers       true;

geometry
{{
    bus.stl {{ type triSurfaceMesh; name bus; }}
{geo}
}}

castellatedMeshControls
{{
    maxLocalCells       6000000;
    maxGlobalCells      30000000;
    minRefinementCells  10;
    maxLoadUnbalance    0.10;
    nCellsBetweenLevels 3;
    features ( {{ file "bus.eMesh"; level 6; }} );
    refinementSurfaces
    {{
        bus {{ level (5 5); patchInfo {{ type wall; inGroups (busGroup); }} }}
    }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
{regions}
    }}
    locationInMesh (-20.0 10.0 12.0);
    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch 3;
    tolerance 2.0;
    nSolveIter 50;
    nRelaxIter 5;
    nFeatureSnapIter 15;
    implicitFeatureSnap false;
    explicitFeatureSnap true;
    multiRegionFeatureSnap false;
}}

addLayersControls
{{
    relativeSizes true;
    layers {{ "bus.*" {{ nSurfaceLayers 4; }} }}
    expansionRatio 1.2;
    finalLayerThickness 0.4;
    minThickness 0.1;
    nGrow 0;
    featureAngle 60;
    slipFeatureAngle 30;
    nRelaxIter 3;
    nSmoothSurfaceNormals 1;
    nSmoothNormals 3;
    nSmoothThickness 10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedialAxisAngle 90;
    nBufferCellsNoExtrude 0;
    nLayerIter 50;
}}

meshQualityControls
{{
    #includeEtc "caseDicts/meshQualityDict"
    minFaceWeight 0.02;
    nSmoothScale 4;
    errorReduction 0.75;
}}

mergeTolerance 1e-6;
""")

    foam(os.path.join(case, "system", "decomposeParDict"), "decomposeParDict",
         f"numberOfSubdomains {N_PROCS};\nmethod scotch;")

    foam(os.path.join(case, "system", "controlDict"), "controlDict", f"""
application     simpleFoam;
startFrom       latestTime;
startTime       0;
stopAt          endTime;
endTime         {N_ITER};
deltaT          1;
writeControl    timeStep;
writeInterval   {N_ITER};
purgeWrite      0;
writeFormat     binary;
writePrecision  8;
writeCompression off;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
    forceCoeffs1
    {{
        type            forceCoeffs;
        libs            (forces);
        writeControl    timeStep;
        writeInterval   1;
        log             false;
        patches         (busGroup);
        rho             rhoInf;
        rhoInf          1;
        liftDir         (0 0 1);
        dragDir         (1 0 0);
        CofR            ({B.L / 2} 0 0);
        pitchAxis       (0 1 0);
        magUInf         {U_INF};
        lRef            {B.L};
        Aref            {a_ref_half};
    }}
    yPlus1
    {{
        type            yPlus;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
    }}
}}
""")

    # fvSchemes, fvSolution and the physical properties are the validated ones
    for name in ("fvSchemes", "fvSolution"):
        shutil.copy(os.path.join(HERE, "templates", name), os.path.join(case, "system", name))
    foam(os.path.join(case, "constant", "transportProperties"), "transportProperties",
         f"transportModel Newtonian;\nnu {NU};")
    foam(os.path.join(case, "constant", "turbulenceProperties"), "turbulenceProperties",
         "simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }")

    # rotatingWallVelocity sets U = -omega x r; with axis +y a NEGATIVE omega
    # moves the contact patch at +U, with the road (checked on the van).
    wheel_bc = "\n".join(
        f"    bus_{n} {{ type rotatingWallVelocity; origin ({xc} 0 {WHEEL_R}); "
        f"axis (0 1 0); omega {-U_INF / WHEEL_R}; value uniform (0 0 0); }}"
        for n, xc in zip(("wheel_front", "wheel_rear"), B.AXLES))
    common = '    #includeEtc "caseDicts/setConstraintTypes"\n'
    walls = lambda wf: f"""
    ground {{ type {wf}; value $internalField; }}
    top    {{ type slip; }}
    side   {{ type slip; }}
    busGroup {{ type {wf}; value $internalField; }}
"""
    fields = {
        "U": ("volVectorField", "[0 1 -1 0 0 0 0]", f"uniform ({U_INF} 0 0)", f"""
    inlet  {{ type fixedValue; value $internalField; }}
    outlet {{ type inletOutlet; inletValue uniform (0 0 0); value $internalField; }}
    ground {{ type fixedValue; value uniform ({U_INF} 0 0); }}
    top    {{ type slip; }}
    side   {{ type slip; }}
    bus_body {{ type noSlip; }}
{wheel_bc}
"""),
        "p": ("volScalarField", "[0 2 -2 0 0 0 0]", "uniform 0", """
    inlet  { type zeroGradient; }
    outlet { type fixedValue; value $internalField; }
    ground { type zeroGradient; }
    top    { type slip; }
    side   { type slip; }
    busGroup { type zeroGradient; }
"""),
        "k": ("volScalarField", "[0 2 -2 0 0 0 0]", f"uniform {K_IN}",
              "\n    inlet  { type fixedValue; value $internalField; }"
              "\n    outlet { type inletOutlet; inletValue $internalField; value $internalField; }"
              + walls("kqRWallFunction")),
        "omega": ("volScalarField", "[0 0 -1 0 0 0 0]", f"uniform {OMEGA_IN}",
                  "\n    inlet  { type fixedValue; value $internalField; }"
                  "\n    outlet { type inletOutlet; inletValue $internalField; value $internalField; }"
                  + walls("omegaWallFunction")),
        "nut": ("volScalarField", "[0 2 -1 0 0 0 0]", "uniform 0", """
    inlet  { type calculated; value uniform 0; }
    outlet { type calculated; value uniform 0; }
    ground { type nutkWallFunction; value uniform 0; }
    top    { type slip; }
    side   { type slip; }
    busGroup { type nutkWallFunction; value uniform 0; }
"""),
    }
    for name, (cls, dim, internal, bcs) in fields.items():
        foam(os.path.join(case, "0.orig", name), name,
             f"dimensions {dim};\ninternalField {internal};\nboundaryField\n{{\n{common}{bcs}}}",
             cls=cls)

    shutil.copy(os.path.join(HERE, "templates", "run.sh"), os.path.join(case, "run.sh"))
    print(f"wrote {case}  (background {nx}x{ny}x{nz} cells of {h0} m; U = {U_INF:.4f} m/s, "
          f"Aref (half) = {a_ref_half:.4f} m^2)")
    return case


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("radius", type=float)
    ap.add_argument("level", choices=list(LEVELS))
    ap.add_argument("--skirt", type=float, default=B.SKIRT)
    a = ap.parse_args()
    write_case(a.radius, a.level, a.skirt)
