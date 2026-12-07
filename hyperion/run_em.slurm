#!/bin/bash
# One physcardems run on Hyperion, single core.
#   cd ~/physcardems && sbatch --export=ALL,CONFIG=configs/POP-HT/em_tref3_plugs1000_free_base_01-08.toml hyperion/run_em.slurm
# Output: runs/<case>/<config name>/ as usual; the Slurm log goes to runs/_logs/.
#SBATCH --job-name=physcardems
#SBATCH --partition=normal
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=48:00:00
#SBATCH --output=runs/_logs/physcardems_%j.out

set -uo pipefail
source ~/physcardems_env.sh
cd ~/physcardems
: "${CONFIG:?set CONFIG=path/to/config.toml when submitting}"
SCRIPT="${SCRIPT:-scripts/run_em.py}"
echo "$(date +%T) node $(hostname), physcardems $(git rev-parse --short HEAD), script $SCRIPT, config $CONFIG"
python3 "$SCRIPT" "$CONFIG"
rc=$?
echo "$(date +%T) exit code $rc"
exit $rc

