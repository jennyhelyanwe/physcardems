#!/usr/bin/env bash
# One-off Hyperion setup for physcardems. Run ONCE, on the LOGIN node, from the repo root:
#
#     bash hyperion/install.sh
#
# Sets the City proxy (Hyperion has no direct internet), installs a pinned Miniforge, creates the
# "simcardemsx" conda environment with dolfinx 0.10.0, installs the pinned cardiac libraries and
# physcardems, and writes ~/physcardems_env.sh, which every run and batch script sources.
# Takes 20-40 minutes, mostly the conda solve. Safe to re-run: anything already in place is skipped.
#
# Versions are pinned so everyone runs the same solver. They match environment/pip-freeze-simcardemsx.txt,
# except scifem, which comes from conda-forge (0.20.0) and must NOT be pip-installed: pip would try to
# build it from source and fail on the system C++ compiler.
(
set -euo pipefail

CONDA_ROOT="${CONDA_ROOT:-$HOME/miniforge3}"
ENV_NAME="${ENV_NAME:-simcardemsx}"
ENV_FILE="${ENV_FILE:-$HOME/physcardems_env.sh}"
MINIFORGE_VERSION="${MINIFORGE_VERSION:-25.3.0-3}"
PROXY="${PROXY:-http://hpc-proxy00.city.ac.uk:3128}"
SIMCARDEMSX_COMMIT="${SIMCARDEMSX_COMMIT:-e1d6a1c46cff7320238a1b2f60101ceb7ce346fa}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

[ -f "$REPO/pyproject.toml" ] || { echo "Run this from the physcardems repo: bash hyperion/install.sh"; exit 1; }
echo "Repo:        $REPO"
echo "Conda:       $CONDA_ROOT"
echo "Environment: $ENV_NAME"

# ---------------------------------------------------------------- 1. proxy
# Hyperion reaches the internet only through the City proxy: conda, pip, wget and git all need it.
export http_proxy="$PROXY" https_proxy="$PROXY"
grep -q "hpc-proxy00" "$HOME/.bashrc" 2>/dev/null || cat >> "$HOME/.bashrc" <<EOF

# City HPC proxy (added by physcardems hyperion/install.sh)
export http_proxy=$PROXY
export https_proxy=$PROXY
EOF
[ -f "$HOME/.condarc" ] || cat > "$HOME/.condarc" <<EOF
channels:
  - conda-forge
channel_priority: strict
proxy_servers:
  http: $PROXY
  https: $PROXY
EOF
git config --global http.proxy "$PROXY"
echo "== Proxy set in ~/.bashrc, ~/.condarc and git"

# ---------------------------------------------------------------- 2. miniforge (conda)
# Our own pinned copy, not the miniforge3 module: that one lives in /opt, which you cannot write to,
# and IT can change it under you.
if [ ! -x "$CONDA_ROOT/bin/conda" ]; then
  echo "== Installing Miniforge $MINIFORGE_VERSION into $CONDA_ROOT"
  INSTALLER="$HOME/Miniforge3-$MINIFORGE_VERSION-Linux-x86_64.sh"
  wget -q -O "$INSTALLER" \
    "https://github.com/conda-forge/miniforge/releases/download/$MINIFORGE_VERSION/Miniforge3-$MINIFORGE_VERSION-Linux-x86_64.sh"
  bash "$INSTALLER" -b -p "$CONDA_ROOT"
  rm -f "$INSTALLER"
else
  echo "== Miniforge already at $CONDA_ROOT"
fi

# shellcheck disable=SC1091
source "$CONDA_ROOT/etc/profile.d/conda.sh"

# ---------------------------------------------------------------- 3. conda environment
if conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "== conda environment '$ENV_NAME' already exists"
else
  echo "== Creating conda environment '$ENV_NAME' (5-15 minutes)"
  conda create -y -n "$ENV_NAME" -c conda-forge --override-channels \
      python=3.12 "fenics-dolfinx=0.10.0" mpich "adios2=*=mpi_mpich*" \
      scifem h5py numba scipy matplotlib git
fi

set +u                      # conda activate trips over 'set -u' in some versions
conda activate "$ENV_NAME"
set -u
python -c "import dolfinx, adios2, scifem; print('dolfinx', dolfinx.__version__, '| scifem', scifem.__version__)"

# ---------------------------------------------------------------- 4. cardiac libraries, pinned
# Every version is given explicitly. Do not use fenicsx-pulse[demo] here: its extras pull a newer
# scifem and pip then tries to compile it.
echo "== Installing the cardiac libraries"
python -m pip install \
    "simcardemsx @ git+https://github.com/ComputationalPhysiology/simcardemsx.git@${SIMCARDEMSX_COMMIT}" \
    fenicsx-pulse==0.12.0 fenicsx-beat==0.10.0 \
    cardiac-geometriesx==0.19.0 cardiac-geometries-core==1.6.0 \
    crossbridge==0.5.0 gotranx==2.9.0 io4dolfinx==1.5.0 fenicsx-ldrb==0.4.3 \
    circulation==0.4.0

echo "== Installing physcardems (editable, so your edits take effect immediately)"
python -m pip install -e "$REPO"

# ---------------------------------------------------------------- 5. environment file
if [ -f "$ENV_FILE" ]; then
  cp "$ENV_FILE" "$ENV_FILE.backup.$(date +%Y%m%d-%H%M%S)"
  echo "== Existing $ENV_FILE backed up"
fi
cat > "$ENV_FILE" <<EOF
# Written by hyperion/install.sh on $(date +%Y-%m-%d). Source this before running anything:
#     source ~/physcardems_env.sh
source $CONDA_ROOT/etc/profile.d/conda.sh
conda activate $ENV_NAME
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
EOF
echo "== Wrote $ENV_FILE"

# ---------------------------------------------------------------- 6. check
python -c "
import dolfinx, pulse, beat, simcardemsx, gotranx, cardiac_geometries, circulation, physcardems, scifem
print('dolfinx', dolfinx.__version__, '| scifem', scifem.__version__, '| pulse', pulse.__version__,
      '| beat', beat.__version__, '| simcardemsx', simcardemsx.__version__)
"
cat <<EOF

Install finished.

  Every new terminal:   source ~/physcardems_env.sh
  Then, from $REPO:
      python scripts/run_em_lvonly.py configs/lv_ellipsoid/baseline.toml

EOF
)