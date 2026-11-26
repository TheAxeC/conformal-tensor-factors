# Sourced by every SLURM job (through hpc/stage.sh): extracts the packed env to /local/$USER/conformal-tensor-factors once per node
# and points the system python3 at its site-packages (the venv's own bin/python is not relocatable). A
# flock lets several jobs on one node share one extract.
ENV_NAME=ctf_env
ENV_TARBALL="${ENV_TARBALL:-$HOME/envs/conformal-tensor-factors_env.tgz}"
STAGE="/local/$USER/conformal-tensor-factors"
if [ ! -f "$ENV_TARBALL" ]; then
  echo "ERROR: $ENV_TARBALL is missing. Build it on the cluster login node, from code/: bash -l hpc/env_build.sh" >&2
  exit 1
fi
mkdir -p "$STAGE"
exec 9>"$STAGE/$ENV_NAME.lock"
flock 9
if [ ! -f "$STAGE/$ENV_NAME.ready" ] || [ "$ENV_TARBALL" -nt "$STAGE/$ENV_NAME.ready" ]; then
  echo "[env_stage $(date +%T)] extracting $ENV_NAME to $STAGE"
  rm -rf "$STAGE/$ENV_NAME"
  tar xzf "$ENV_TARBALL" -C "$STAGE"
fi
touch "$STAGE/$ENV_NAME.ready"
flock -u 9
export PY=/usr/bin/python3
# The site-packages folder is named after the python that built the env; the node's python must match.
ENV_PY=$(ls "$STAGE/$ENV_NAME/lib" | grep -m1 '^python3\.')
NODE_PY=$($PY -c 'import sys; print("python%d.%d" % sys.version_info[:2])')
if [ "$ENV_PY" != "$NODE_PY" ]; then
  echo "ERROR: env built for $ENV_PY, but $PY on $(hostname) is $NODE_PY; resubmit with --exclude=$(hostname)" >&2
  exit 1
fi
export PYTHONPATH="$STAGE/$ENV_NAME/lib/$ENV_PY/site-packages${PYTHONPATH:+:$PYTHONPATH}"
