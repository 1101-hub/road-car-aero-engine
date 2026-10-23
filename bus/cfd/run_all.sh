#!/bin/bash
# Mesh and solve the medium and fine NASA-van cases one after another, then
# summarise. Each case uses all 10 cores, so cases never run concurrently.
#
#     bash bus/cfd/run_all.sh
set -e
cd "$(dirname "$0")/../.."
for level in medium fine; do
    for config in A_square B_rounded; do
        case_dir=bus/cfd/runs/nasa_${config}_${level}
        if grep -qs "^End" "$case_dir/log.simpleFoam"; then
            echo "skip $config $level (already solved)"
            continue
        fi
        python bus/cfd/make_case.py "$config" "$level"
        echo "start $config $level $(date)"
        bash "$case_dir/run.sh" > "$case_dir/log.run" 2>&1
        echo "end   $config $level $(date)"
        python bus/cfd/analyze.py | tail -n 6
    done
done
