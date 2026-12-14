#!/bin/bash
# Build the conformal-tensor-factors Python env on the cluster login node's /tmp and pack it to one tarball
# ($ENV_TARBALL of hpc/paths.sh); env_stage.sh extracts it to /local on each compute node. An env on NFS home imports
# slowly. Installing packages is the only thing this does on the login node; nothing is computed there.
# The env carries its own Python (hpc/python.sh) and installs the exact packages of hpc/requirements-lock.txt.
#   bash -l hpc/env_build.sh     (on the login node, from code/)
set -euo pipefail
export PYTHONNOUSERSITE=1   # pip ignores ~/.local, so every locked package is installed into the env itself
CTF_CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$CTF_CODE_DIR/hpc/paths.sh"
source "$CTF_CODE_DIR/hpc/python.sh"
HERE="$CTF_CODE_DIR/hpc"
ENV_NAME=ctf_env
BUILD=/tmp/$USER/${ENV_NAME}_build
export TMPDIR=/tmp
rm -rf "$BUILD"; mkdir -p "$BUILD"; cd "$BUILD"
if [ -n "${ENV_PYTHON:-}" ]; then PYBIN="$ENV_PYTHON"; else fetch_python 3.12.3 "$BUILD/$ENV_NAME"; PYBIN="$BUILD/$ENV_NAME/python/bin/python3"; fi
echo "##### ENV BUILD on $(hostname) $(date) #####"; "$PYBIN" --version
"$PYBIN" -m venv "$BUILD/$ENV_NAME"
source "$BUILD/$ENV_NAME/bin/activate"
python -m pip install --no-cache-dir --no-deps -r "$HERE/requirements-lock.txt"
python -c "import numpy, scipy, pandas, wfdb, matplotlib; print('env OK | numpy', numpy.__version__, '| scipy', scipy.__version__, '| pandas', pandas.__version__, '| matplotlib', matplotlib.__version__)"
deactivate
mkdir -p "$(dirname "$ENV_TARBALL")"
tar czf "$ENV_TARBALL" -C "$BUILD" "$ENV_NAME"
ls -la "$ENV_TARBALL"
rm -rf "$BUILD"
echo "##### ENV BUILD DONE $(date) #####"
