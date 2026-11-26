#!/bin/bash
# Build the conformal-tensor-factors Python env on the cluster login node's /tmp and pack it to one tarball
# ($ENV_TARBALL of hpc/paths.sh); env_stage.sh extracts it to /local on each compute node. An env on NFS home imports
# slowly. Installing packages is the only thing this does on the login node; nothing is computed there.
#   bash -l hpc/env_build.sh     (on the login node, from code/)
set -euo pipefail
CTF_CODE_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
source "$CTF_CODE_DIR/hpc/paths.sh"
ENV_NAME=ctf_env
BUILD=/tmp/$USER/${ENV_NAME}_build
PYBIN=/usr/bin/python3
export TMPDIR=/tmp
echo "##### ENV BUILD on $(hostname) $(date) #####"; $PYBIN --version
rm -rf "$BUILD"; mkdir -p "$BUILD"; cd "$BUILD"
$PYBIN -m venv venv
source venv/bin/activate
python -m pip install --no-cache-dir -U pip setuptools wheel
python -m pip install --no-cache-dir -r "$CTF_CODE_DIR/requirements.txt"
python -c "import numpy, scipy, pandas, wfdb, matplotlib; print('env OK | numpy', numpy.__version__, '| scipy', scipy.__version__, '| pandas', pandas.__version__, '| matplotlib', matplotlib.__version__)"
deactivate
mv venv "$ENV_NAME"; mkdir -p "$(dirname "$ENV_TARBALL")"
tar czf "$ENV_TARBALL" -C "$BUILD" "$ENV_NAME"
ls -la "$ENV_TARBALL"
rm -rf "$BUILD"
echo "##### ENV BUILD DONE $(date) #####"
