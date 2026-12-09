#!/usr/bin/env bash
set -euo pipefail
case "$FROOT" in /run/user/"$FHOST_UID"/f4939.*) ;; *) exit 2 ;; esac
test "$(id -u)" = 0
test "$(findmnt -n -o PROPAGATION --target /)" = private
# These mount points are local to the detached mount namespace. Do not read
# root-pinned operator anchors or permit accidental use of the live home store.
mount --bind "$FROOT/empty" /etc/local-operator/operators
mount --bind "$FROOT/empty" "$FHOST_HOME/.local-operator"
if [[ -d /run/systemd ]]; then mount --bind "$FROOT/empty" /run/systemd; fi
test -z "$(ls -A /etc/local-operator/operators)"
test -z "$(ls -A "$FHOST_HOME/.local-operator")"
ip link set lo up
printf 'Isolation: private mounts, masked anchors and live config, separate PID and network namespaces (loopback only)\n'
cd "$FROOT/work"
case "${1:-check}" in
  check) exec "$FBUILD/bin/python" -IB "$FROOT/check.py" ;;
  render) exec "$FBUILD/bin/python" -IB "$FROOT/render.py" ;;
  *) exit 2 ;;
esac
