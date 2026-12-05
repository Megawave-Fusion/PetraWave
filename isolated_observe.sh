#!/usr/bin/env bash
# Recompute absorption from a solved field and physical inputs inside a clean Linux mount namespace.
set -euo pipefail
pkg=$(cd -- "$(dirname -- "$0")" && pwd)
case_id=${1:?Supply HD28_N8, HD07_N12 or TEST1}
out=$(cd -- "${2:?Supply a solved output directory}" && pwd)
shift 2
case "$case_id" in HD28_N8|HD07_N12|TEST1) ;; *) exit 2;; esac
py=$(command -v "${PYTHON:-python3}")
prefix=$("$py" -c 'import sys;print(sys.prefix)')
mounts=()
inputs=(torica.inp observation_grid.npz)
if [[ "$case_id" == TEST1 ]]; then inputs+=(equigs_19314 profnt_19314a g019314.T06500); fi
for file in "${inputs[@]}"; do
  mounts+=(--ro-bind "$pkg/cases/$case_id/$file" "/app/cases/$case_id/$file")
done
for file in observe.py rebuild.py run.py; do mounts+=(--ro-bind "$pkg/$file" "/app/$file"); done
exec bwrap --die-with-parent --unshare-net --unshare-pid --clearenv \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
  --ro-bind /etc /etc --ro-bind "$prefix" "$prefix" --proc /proc --dev /dev --tmpfs /tmp \
  --dir /tmp/home --ro-bind "$pkg/native" /app/native "${mounts[@]}" --bind "$out" /out \
  --chdir /out --setenv HOME /tmp/home --setenv PATH "$prefix/bin:/usr/bin" \
  --setenv LD_LIBRARY_PATH "$prefix/lib" --setenv PYTHONNOUSERSITE 1 \
  --setenv OPENBLAS_NUM_THREADS 1 --setenv OMP_NUM_THREADS 1 --setenv MPLCONFIGDIR /tmp/mpl \
  "$py" -B /app/observe.py "$case_id" /out "$@"

