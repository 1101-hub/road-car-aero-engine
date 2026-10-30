#!/bin/bash
# Run the pre-registered bus sweep (README, step 2) one case at a time; each
# case uses all 10 cores. A case whose solver log ends in "End" is skipped, and
# a case already meshed is not meshed again.
#
#     bash bus/cfd/run_bus_sweep.sh                 # radii 0.15 0 0.30 0.52, coarse
#     bash bus/cfd/run_bus_sweep.sh medium 0.15 0.52
set -e
cd "$(dirname "$0")/../.."
LEVEL=${1:-coarse}; shift || true
RADII=${*:-0.15 0 0.30 0.52}
SKIRT=${SKIRT:-0.40}
OF=bus/cfd/of.sh
N=10
for r in $RADII; do
    tag=$(python -c "print(f'bus_r{round($r*100):02d}_skirt{round($SKIRT*100)}_$LEVEL')")
    C=bus/cfd/runs/$tag
    if grep -qs "^End" "$C/log.simpleFoam"; then echo "skip $tag (solved)"; continue; fi
    [ -d "$C" ] || python bus/cfd/make_bus_case.py "$r" "$LEVEL" --skirt "$SKIRT"
    echo "start $tag $(date)"
    run() { echo "  == $1"; "$OF" "$C" "${@:2}" > "$C/log.$1" 2>&1; }
    if ! grep -qs "Finished meshing without any errors" "$C/log.snappyHexMesh"; then
        run surfaceFeatureExtract surfaceFeatureExtract.exe
        run blockMesh blockMesh.exe
        run decomposePar decomposePar.exe -force
        run snappyHexMesh mpiexec -n $N snappyHexMesh.exe -parallel -overwrite
    fi
    run checkMesh mpiexec -n $N checkMesh.exe -parallel -constant
    for d in "$C"/processor*; do rm -rf "$d/0"; cp -r "$C/0.orig" "$d/0"; done
    run potentialFoam mpiexec -n $N potentialFoam.exe -parallel -writephi
    run simpleFoam mpiexec -n $N simpleFoam.exe -parallel
    echo "end   $tag $(date)"
done
