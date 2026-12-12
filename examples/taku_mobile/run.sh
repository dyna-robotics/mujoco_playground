#!/usr/bin/env bash
# Copyright 2026 Dyna Robotics. Licensed under Apache-2.0.
set -euo pipefail
cd "$(dirname "$0")"
rev=526cc497b73413ecd990200b926be9357c6e6b26
if [[ ! -d menagerie ]]; then
  git clone --filter=blob:none --sparse https://github.com/google-deepmind/mujoco_menagerie.git menagerie
  git -C menagerie sparse-checkout set dyna_taku
  git -C menagerie checkout --detach "$rev"
fi
if [[ "$(git -C menagerie rev-parse HEAD)" != "$rev" || ! -f menagerie/dyna_taku/scene.xml ]]; then
  echo "Expected a sparse Menagerie checkout with dyna_taku at $rev" >&2
  exit 1
fi
runner=(uv run --no-project --python 3.11 --with mujoco==3.14.0)
exe=python
if [[ "$(uname -s)" == Darwin && " $* " != *' --check '* ]]; then
  # mjpython loads the uv-managed Python shared library from outside its app.
  libdir=$("${runner[@]}" python -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')
  export DYLD_FALLBACK_LIBRARY_PATH="$libdir:${DYLD_FALLBACK_LIBRARY_PATH:-/usr/local/lib:/usr/lib}"
  exe=mjpython
fi
exec "${runner[@]}" "$exe" replay.py "$@"
