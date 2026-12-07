#!/usr/bin/env bash
# Run on Linux x86_64 with bubblewrap, Python 3.12 and the numerical environment installed.
set -euo pipefail
pkg=$(cd -- "$(dirname -- "$0")" && pwd)
case_id=${1:?Supply HD28_N8, HD07_N12 or TEST1}
dest=${2:?Supply an empty output directory}
case "$case_id" in HD28_N8|HD07_N12|TEST1) ;; *) exit 2;; esac
mkdir -p -- "$dest"
dest=$(cd -- "$dest" && pwd)
py=$(command -v "${PYTHON:-python3}")
prefix=$("$py" -c 'import sys;print(sys.prefix)')
site=$("$py" -c 'import site;print(site.getusersitepackages() if site.ENABLE_USER_SITE else "")')
mounts=()
mounts+=(--ro-bind "$pkg/precise_trace.py" /app/precise_trace.py)
[[ ! -d "$site" ]] || mounts+=(--ro-bind "$site" "$site")
args=()
if [[ $# == 3 ]]; then
  ops=$(cd -- "$3" && pwd)
  mounts+=(--ro-bind "$ops" /operators)
  args+=(--assembled /operators)
  mounts+=(--ro-bind "$pkg/cases/$case_id/torica.inp" "/app/cases/$case_id/torica.inp")
  if [[ "$case_id" != TEST1 ]]; then
    mounts+=(--ro-bind "$pkg/cases/$case_id/mesh.npz" "/app/cases/$case_id/mesh.npz")
  fi
else
  mounts+=(--ro-bind "$pkg/cases/$case_id" "/app/cases/$case_id")
fi
exec bwrap --die-with-parent --unshare-net --unshare-pid --clearenv \
  --ro-bind /usr /usr --symlink usr/bin /bin --symlink usr/lib /lib --symlink usr/lib64 /lib64 \
  --ro-bind /etc /etc --ro-bind "$prefix" "$prefix" "${mounts[@]}" \
  --proc /proc --dev /dev --tmpfs /tmp --dir /tmp/home \
  --ro-bind "$pkg/native" /app/native --ro-bind "$pkg/run.py" /app/run.py \
  --bind "$dest" /out --chdir /out \
  --setenv HOME /tmp/home --setenv PATH "$prefix/bin:/usr/bin" --setenv PYTHONPATH "$site" \
  --setenv LD_LIBRARY_PATH "$prefix/lib" --setenv OPENBLAS_NUM_THREADS "${BLAS_THREADS:-2}" \
  --setenv OMP_NUM_THREADS 1 --setenv NUMBA_CACHE_DIR /tmp/numba --setenv MPLCONFIGDIR /tmp/mpl \
  "$py" -B /app/run.py "$case_id" /out "${args[@]}"

