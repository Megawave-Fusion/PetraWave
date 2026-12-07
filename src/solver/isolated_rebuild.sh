#!/usr/bin/env bash
# Rebuild using read-only physical inputs and mesh controls, with no preassembled matrices mounted.
set -euo pipefail
pkg=$(cd -- "$(dirname -- "$0")" && pwd)
id=${1:?Supply case}; dest=${2:?Supply scratch path outside package}; shift 2
case "$id" in HD28_N8|HD07_N12) files=(torica.inp mesh.npz vacuum.json);; TEST1) files=(torica.inp equigs_19314 profnt_19314a g019314.T06500 annulus.json);; *) exit 2;; esac
mkdir -p -- "$dest"
dest=$(cd -- "$dest" && pwd)
case "$dest/" in "$pkg/"*) echo "Choose an output outside the package" >&2; exit 2;; esac
py=$(command -v "${PYTHON:-python3}")
prefix=$("$py" -c 'import sys;print(sys.prefix)')
site=$("$py" -c 'import site;print(site.getusersitepackages() if site.ENABLE_USER_SITE else "")')
binds=()
binds+=(--ro-bind "$pkg/precise_trace.py" /app/precise_trace.py)
[[ ! -d "$site" ]] || binds+=(--ro-bind "$site" "$site")
for f in "${files[@]}"; do binds+=(--ro-bind "$pkg/cases/$id/$f" "/app/cases/$id/$f"); done
bwrap --die-with-parent --unshare-net --unshare-pid --clearenv \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
  --ro-bind /etc /etc --ro-bind "$prefix" "$prefix" --proc /proc --dev /dev --tmpfs /tmp --dir /tmp/home \
  --ro-bind "$pkg/native" /app/native --ro-bind "$pkg/run.py" /app/run.py --ro-bind "$pkg/rebuild.py" /app/rebuild.py \
  "${binds[@]}" --bind "$dest" /out --chdir /out --setenv HOME /tmp/home --setenv PATH "$prefix/bin:/usr/bin" \
  --setenv PYTHONPATH "$site" --setenv LD_LIBRARY_PATH "$prefix/lib" --setenv OPENBLAS_NUM_THREADS "${BLAS_THREADS:-2}" \
  --setenv OMP_NUM_THREADS 1 --setenv NUMBA_CACHE_DIR /tmp/numba --setenv MPLCONFIGDIR /tmp/mpl \
  "$py" -B /app/rebuild.py "$id" /out "$@"

