#!/bin/bash
# Isolated runner: fresh HOME/config, no CMUX_*/LOP_*, PATH without cmux.
W=${BAB_WORKTREE:?set BAB_WORKTREE to the checkout under test (its own .venv and extension/node_modules)}
ISO=$(mktemp -d /tmp/lo-bab.XXXXXX)
NODE_BIN=$(dirname "$(command -v node)")
env -i HOME="$ISO" LOCAL_OPERATOR_CONFIG_DIR="$ISO/.local-operator" PATH="/usr/bin:/bin:$NODE_BIN" \
  TERM=xterm-256color ${BAB_DEBUG:+BAB_DEBUG=1} BAB_WORKTREE="${BAB_WORKTREE:-$W}" ${BAB_EXT_VERSION:+BAB_EXT_VERSION=$BAB_EXT_VERSION} \
  "${BAB_PY:-$W/.venv/bin/python}" "$(dirname "$0")/$1" "${@:2}"
rc=$?
rm -rf "$ISO"
exit $rc
