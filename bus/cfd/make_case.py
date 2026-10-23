"""
Write an OpenFOAM case for the NASA test van (validation of front-corner
rounding). Steady RANS, k-omega SST with wall functions, half model with a
symmetry plane, moving ground and rotating wheels, following the settings of
OpenFOAM's motorBike tutorial.

    python bus/cfd/make_case.py A_square medium      # -> bus/cfd/runs/nasa_A_square_medium
    bash bus/cfd/runs/nasa_A_square_medium/run.sh

Mesh levels set the background cell size h0 (refinement levels are relative to
it): coarse 0.80 m, medium 0.64 m, fine 0.50 m, a ratio of about 1.25 between
levels. The near-wall cell sizes are h0/32 on the surfaces and h0/64 at
feature edges.
"""

import argparse
import math
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import geometry as G                                                # noqa: E402

U_INF = 60 * 0.44704             # 60 mph, the speed of NASA's tabulated Cd
NU = 1.5e-5                      # m^2/s
A_REF_HALF = G.W * G.H_BOX / 2   # half of NASA's 35.3 ft^2 box cross-section
WHEEL_R = G.WHEEL_D / 2 - 0.005  # axle height above the road = rolling radius
TURB_I, TURB_L = 0.01, 1.0       # calm air: 1% intensity, 1 m length scale
K_IN = 1.5 * (TURB_I * U_INF) ** 2
OMEGA_IN = math.sqrt(K_IN) / (0.09 ** 0.25 * TURB_L)
LEVELS = {"coarse": 0.80, "medium": 0.64, "fine": 0.50}
N_PROCS = 10
# The coarse square-van run (2500 iterations) settled by iteration 500: the
# 250-iteration means from 500 to 2500 all lie within 0.9595-0.9599. 1500
# iterations, averaged over the last 500, are enough on the finer meshes.
N_ITER = 1500

HEADER = """FoamFile
{{
    version     2.0;
    format      ascii;
    class       {cls};
    object      {obj};
}}
"""


def foam(path, obj, body, cls="dictionary"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="\n") as fh:
        fh.write(HEADER.format(cls=cls, obj=obj) + body.strip() + "\n")


def write_case(config, level):
    h0 = LEVELS[level]
    case = os.path.join(HERE, "runs", f"nasa_{config}_{level}")
    if os.path.exists(case):
        shutil.rmtree(case)
    os.makedirs(os.path.join(case, "constant", "triSurface"))
    shutil.copy(os.path.join(G.OUT, f"van_{config}.stl"),
                os.path.join(case, "constant", "triSurface", "van.stl"))

    # ── background mesh: cubic cells of size h0 ──────────────────────────────
    x0, nx = -4 * G.L, math.ceil(14 * G.L / h0)
    ny, nz = math.ceil(12.0 / h0), math.ceil(14.0 / h0)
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
van.stl
{
    extractionMethod    extractFromSurface;
    includedAngle       150;
    subsetFeatures { nonManifoldEdges no; openEdges yes; }
    writeObj            no;
}
""")

    boxes = [  # (name, min, max, level)
        ("box1", (-3.0, 0, 0), (25.0, 4.0, 5.0), 2),
        ("box2", (-1.5, 0, 0), (15.0, 2.2, 3.4), 3),
        ("box3", (-0.6, 0, 0), (9.0, 1.6, 2.7), 4),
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
    van.stl {{ type triSurfaceMesh; name van; }}
{geo}
}}

castellatedMeshControls
{{
    maxLocalCells       4000000;
    maxGlobalCells      20000000;
    minRefinementCells  10;
    maxLoadUnbalance    0.10;
    nCellsBetweenLevels 3;
    features ( {{ file "van.eMesh"; level 6; }} );
    refinementSurfaces
    {{
        van {{ level (5 5); patchInfo {{ type wall; inGroups (vanGroup); }} }}
    }}
    resolveFeatureAngle 30;
    refinementRegions
    {{
{regions}
    }}
    locationInMesh (-10.0 6.0 7.0);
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
    layers {{ "van.*" {{ nSurfaceLayers 4; }} }}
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
        patches         (vanGroup);
        rho             rhoInf;
        rhoInf          1;
        liftDir         (0 0 1);
        dragDir         (1 0 0);
        CofR            ({G.L / 2} 0 0);
        pitchAxis       (0 1 0);
        magUInf         {U_INF};
        lRef            {G.L};
        Aref            {A_REF_HALF};
    }}
    yPlus1
    {{
        type            yPlus;
        libs            (fieldFunctionObjects);
        writeControl    writeTime;
    }}
}}
""")

    foam(os.path.join(case, "system", "fvSchemes"), "fvSchemes", """
ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default         none;
    div(phi,U)      bounded Gauss linearUpwindV grad(U);
    turbulence      bounded Gauss upwind;
    div(phi,k)      $turbulence;
    div(phi,omega)  $turbulence;
    div((nuEff*dev2(T(grad(U))))) Gauss linear;
}
laplacianSchemes     { default Gauss linear limited corrected 0.33; }
interpolationSchemes { default linear; }
snGradSchemes        { default limited corrected 0.33; }
wallDist             { method meshWave; }
""")

    foam(os.path.join(case, "system", "fvSolution"), "fvSolution", """
solvers
{
    p     { solver GAMG; smoother GaussSeidel; tolerance 1e-7; relTol 0.01; }
    Phi   { $p; }
    "(U|k|omega)" { solver smoothSolver; smoother GaussSeidel; tolerance 1e-8; relTol 0.1; nSweeps 1; }
}
SIMPLE
{
    nNonOrthogonalCorrectors 0;
    consistent yes;
}
potentialFlow { nNonOrthogonalCorrectors 10; }
relaxationFactors { equations { U 0.9; k 0.7; omega 0.7; } }
cache { grad(U); }
""")

    foam(os.path.join(case, "constant", "transportProperties"), "transportProperties",
         f"transportModel Newtonian;\nnu {NU};")
    foam(os.path.join(case, "constant", "turbulenceProperties"), "turbulenceProperties",
         "simulationType RAS;\nRAS { RASModel kOmegaSST; turbulence on; printCoeffs on; }")

    # ── initial and boundary conditions (written to 0.orig) ──────────────────
    # rotatingWallVelocity sets U = -omega x r. With axis +y, a NEGATIVE omega
    # moves the contact patch at +U, with the road. Checked on the coarse mesh:
    # a positive omega gave Ux = -26.8 m/s at the contact patch.
    wheel_bc = "\n".join(
        f"    van_{n} {{ type rotatingWallVelocity; origin ({xc} 0 {WHEEL_R}); "
        f"axis (0 1 0); omega {-U_INF / WHEEL_R}; value uniform (0 0 0); }}"
        for n, xc in zip(("wheel_front", "wheel_rear"), G.WHEEL_X))
    common = '    #includeEtc "caseDicts/setConstraintTypes"\n'
    fields = {
        "U": ("volVectorField", "[0 1 -1 0 0 0 0]", f"uniform ({U_INF} 0 0)", f"""
    inlet  {{ type fixedValue; value $internalField; }}
    outlet {{ type inletOutlet; inletValue uniform (0 0 0); value $internalField; }}
    ground {{ type fixedValue; value uniform ({U_INF} 0 0); }}
    top    {{ type slip; }}
    side   {{ type slip; }}
    van_body {{ type noSlip; }}
{wheel_bc}
"""),
        "p": ("volScalarField", "[0 2 -2 0 0 0 0]", "uniform 0", """
    inlet  { type zeroGradient; }
    outlet { type fixedValue; value $internalField; }
    ground { type zeroGradient; }
    top    { type slip; }
    side   { type slip; }
    vanGroup { type zeroGradient; }
"""),
        "k": ("volScalarField", "[0 2 -2 0 0 0 0]", f"uniform {K_IN}", """
    inlet  { type fixedValue; value $internalField; }
    outlet { type inletOutlet; inletValue $internalField; value $internalField; }
    ground { type kqRWallFunction; value $internalField; }
    top    { type slip; }
    side   { type slip; }
    vanGroup { type kqRWallFunction; value $internalField; }
"""),
        "omega": ("volScalarField", "[0 0 -1 0 0 0 0]", f"uniform {OMEGA_IN}", """
    inlet  { type fixedValue; value $internalField; }
    outlet { type inletOutlet; inletValue $internalField; value $internalField; }
    ground { type omegaWallFunction; value $internalField; }
    top    { type slip; }
    side   { type slip; }
    vanGroup { type omegaWallFunction; value $internalField; }
"""),
        "nut": ("volScalarField", "[0 2 -1 0 0 0 0]", "uniform 0", """
    inlet  { type calculated; value uniform 0; }
    outlet { type calculated; value uniform 0; }
    ground { type nutkWallFunction; value uniform 0; }
    top    { type slip; }
    side   { type slip; }
    vanGroup { type nutkWallFunction; value uniform 0; }
"""),
    }
    for name, (cls, dim, internal, bcs) in fields.items():
        foam(os.path.join(case, "0.orig", name), name,
             f"dimensions {dim};\ninternalField {internal};\nboundaryField\n{{\n{common}{bcs}}}",
             cls=cls)

    of = os.path.join(HERE, "of.sh").replace("\\", "/")
    with open(os.path.join(case, "run.sh"), "w", newline="\n") as fh:
        fh.write(f"""#!/bin/bash
# Mesh and solve one case. Logs go to log.*; force coefficients to
# postProcessing/forceCoeffs1/0/coefficient.dat.
set -e
C="$(cd "$(dirname "$0")" && pwd)"
OF="{of}"
N={N_PROCS}
run() {{ echo "== $1"; "$OF" "$C" "${{@:2}}" > "$C/log.$1" 2>&1; }}
run surfaceFeatureExtract surfaceFeatureExtract.exe
run blockMesh blockMesh.exe
run decomposePar decomposePar.exe -force
run snappyHexMesh mpiexec -n $N snappyHexMesh.exe -parallel -overwrite
run checkMesh mpiexec -n $N checkMesh.exe -parallel -constant
for d in "$C"/processor*; do rm -rf "$d/0"; cp -r "$C/0.orig" "$d/0"; done
run potentialFoam mpiexec -n $N potentialFoam.exe -parallel -writephi
run simpleFoam mpiexec -n $N simpleFoam.exe -parallel
echo "done"
""")
    print(f"wrote {case}  (background {nx}x{ny}x{nz} cells of {h0} m; "
          f"U = {U_INF:.4f} m/s, k = {K_IN:.4g}, omega = {OMEGA_IN:.4g}, "
          f"Aref (half) = {A_REF_HALF:.5f} m^2)")
    return case


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("config", choices=["A_square", "B_rounded"])
    ap.add_argument("level", choices=list(LEVELS))
    a = ap.parse_args()
    write_case(a.config, a.level)
