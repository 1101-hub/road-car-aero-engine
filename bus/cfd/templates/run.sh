#!/bin/bash
# Mesh and solve one case. Logs go to log.*; force coefficients to
# postProcessing/forceCoeffs1/0/coefficient.dat.
set -e
C="$(cd "$(dirname "$0")" && pwd)"
OF="$(cd "$C/../.." && pwd)/of.sh"     # bus/cfd/of.sh, two levels up from a case
N=10
run() { echo "== $1"; "$OF" "$C" "${@:2}" > "$C/log.$1" 2>&1; }
run surfaceFeatureExtract surfaceFeatureExtract.exe
run blockMesh blockMesh.exe
run decomposePar decomposePar.exe -force
run snappyHexMesh mpiexec -n $N snappyHexMesh.exe -parallel -overwrite
run checkMesh mpiexec -n $N checkMesh.exe -parallel -constant
for d in "$C"/processor*; do rm -rf "$d/0"; cp -r "$C/0.orig" "$d/0"; done
run potentialFoam mpiexec -n $N potentialFoam.exe -parallel -writephi
run simpleFoam mpiexec -n $N simpleFoam.exe -parallel
echo "done"
