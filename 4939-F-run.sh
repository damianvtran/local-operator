#!/usr/bin/env bash
set -Eeuo pipefail
set -m
s="$LOCAL_OPERATOR_SCRATCHPAD"
build="$HOME"/.local/share/lop/generations/20261209T092357Z-0.118.36/tools/local-operator
r=$1
log=$2
host_uid=$(id -u)
case "$r" in /run/user/"$host_uid"/f4939.*) ;; *) exit 2 ;; esac
test -d "$r" && test -O "$r" && test ! -L "$r"
test "$(readlink -f "$(command -v lop)")" = "$build/bin/lop"
mode=${3:-check}
case "$mode" in check|render|render-only) ;; *) exit 2 ;; esac
pid=
reap(){
  if [[ -n "$pid" ]]; then
    if kill -0 "$pid" 2>/dev/null; then kill -TERM -- "-$pid"; fi
    wait "$pid" || :
  fi
}
trap reap EXIT
if [[ "$mode" == render-only ]]; then
  test -s "$r/cold-wake-sids.json" && test -d "$r/home" && test -d "$r/config" && test -z "$(ls -A "$r/empty")"
else
  test -z "$(ls -A "$r")"
  mkdir -m 700 "$r"/{home,config,agent-home,xdg-config,xdg-cache,xdg-data,xdg-state,xdg-run,tmp,work,empty}
  cp "$s/4939-F-check.py" "$r/check.py"
fi
cp "$s/4939-F-namespace.sh" "$r/ns.sh"
run_ns(){
  local mode=$1 out=$2 limit=$3 rc=0
  timeout --foreground --kill-after=5s "$limit" env -i PATH=/usr/bin:/bin:/usr/sbin HOME="$r/home" \
    USER="$(id -un)" LOGNAME="$(id -un)" LOCAL_OPERATOR_CONFIG_DIR="$r/config" LOCAL_OPERATOR_HOME="$r/agent-home" \
    XDG_CONFIG_HOME="$r/xdg-config" XDG_CACHE_HOME="$r/xdg-cache" XDG_DATA_HOME="$r/xdg-data" \
    XDG_STATE_HOME="$r/xdg-state" XDG_RUNTIME_DIR="$r/xdg-run" TMPDIR="$r/tmp" \
    LANG=C.UTF-8 TERM=xterm-256color PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 \
    GIT_CONFIG_SYSTEM=/dev/null GIT_CONFIG_GLOBAL=/dev/null GIT_TERMINAL_PROMPT=0 GIT_ASKPASS=/bin/false \
    FROOT="$r" FBUILD="$build" FHOST_UID="$host_uid" FHOST_HOME="$HOME" unshare --user --map-root-user --mount --propagation private --net \
    --pid --fork --kill-child=SIGKILL --mount-proc -- /bin/bash "$r/ns.sh" "$mode" >"$out" 2>&1 &
  pid=$!
  wait "$pid" || rc=$?
  pid=
  printf '%s namespace command reaped; rc=%s\n' "$mode" "$rc"
  tail -n 28 "$out" | cut -c1-1100
  return "$rc"
}
if [[ "$mode" != render-only ]]; then run_ns check "$log" 195s; fi
if [[ "$mode" == render || "$mode" == render-only ]]; then
  cp "$s/4939-F-render.py" "$r/render.py"
  git -C "$HOME/local-operator" show 71a6b22720669e45a27a0bccef4193b9157b9aa6:scripts/visual_capture.py >"$r/visual_capture.py"
  run_ns render "${log%.log}-render.log" 60s
  rsvg-convert "$r/v0.118.36-f4939.svg" -o "$s/4939-F-v0.118.36.png"
  cp "$r/v0.118.36-f4939.geometry.json" "$s/4939-F-v0.118.36.geometry.json"
  file "$s/4939-F-v0.118.36.png"
fi
