#!/bin/bash
# The one documented command: rebuilds every result in results/ from the raw inputs on a SLURM cluster, then every
# figure and table (paper.py), by submitting the dependency graph of hpc/run_all.sh. Run on the cluster login node:
#   bash run_all.sh             check the prerequisites and submit
#   bash run_all.sh --dry-run   check the prerequisites and print every sbatch line, submitting nothing
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/hpc/run_all.sh" "$@"
