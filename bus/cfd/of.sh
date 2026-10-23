#!/bin/bash
# Run an OpenFOAM (native Windows build, v2412) command from Git Bash.
#
#     bus/cfd/of.sh <case directory> <command> [arguments...]
#
# Sets the variables that setEnvVariables-v2412.bat sets for cmd.exe, using
# Windows-style paths, which the MinGW executables expect.
set -euo pipefail

OFROOT=${OFROOT:-/d/OpenFOAM/v2412}
PROJ=$OFROOT/msys64/home/ofuser/OpenFOAM/OpenFOAM-v2412
BIN=$PROJ/platforms/win64MingwDPInt32Opt/bin

export WM_PROJECT=OpenFOAM
export WM_PROJECT_VERSION=v2412
export WM_PROJECT_DIR=$(cygpath -w "$PROJ")
export WM_THIRD_PARTY_DIR=$(cygpath -w "$PROJ/ThirdParty-v2412")
export FOAM_SIGFPE=1
export HOME_OF=$(cygpath -w "$OFROOT/msys64/home/ofuser/OpenFOAM")
export PATH="$BIN:$BIN/msmpi:$PATH"
if [ -d "/c/Program Files/Microsoft MPI/Bin" ]; then
    export PATH="/c/Program Files/Microsoft MPI/Bin:$PATH"
fi

case_dir=$1; shift
cd "$case_dir"
exec "$@"
