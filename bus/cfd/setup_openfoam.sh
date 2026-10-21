#!/bin/bash
# Install OpenFOAM (the openfoam.com release) inside WSL Ubuntu. Run once, from
# the Ubuntu terminal; it asks for your Ubuntu password:
#
#     bash /mnt/d/PythonProject/bus/cfd/setup_openfoam.sh
#
set -euo pipefail

curl -fsSL https://dl.openfoam.com/add-debian-repo.sh | sudo bash
sudo apt-get update

# Newest packaged release, e.g. openfoam2606-default
PKG=$(apt-cache search --names-only '^openfoam[0-9]+-default$' | awk '{print $1}' | sort -V | tail -1)
if [ -z "$PKG" ]; then
    echo "No openfoam*-default package found in the repository." >&2
    exit 1
fi
echo "Installing $PKG"
sudo apt-get install -y "$PKG" python3-numpy

VER=${PKG%-default}
BASHRC=/usr/lib/openfoam/$VER/etc/bashrc
if [ ! -f "$BASHRC" ]; then
    BASHRC=$(ls /usr/lib/openfoam/*/etc/bashrc | sort -V | tail -1)
fi
# Make every new shell know where OpenFOAM is.
grep -q "OPENFOAM_BASHRC" ~/.bashrc || echo "export OPENFOAM_BASHRC=$BASHRC" >> ~/.bashrc

source "$BASHRC"
echo
echo "OpenFOAM $WM_PROJECT_VERSION installed at $WM_PROJECT_DIR"
simpleFoam -help | head -n 3
nproc
free -g
