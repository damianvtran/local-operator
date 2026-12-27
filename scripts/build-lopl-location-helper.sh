#!/usr/bin/env bash
# Assemble LOPLocation.app from Swift source for macOS local GPS fixes.
#
# Usage:
#   scripts/build-lopl-location-helper.sh [--output-dir PATH]
#
# Default output is local_operator/places/macos/LOPLocation.app (the first
# bundled path `places/mac_helper.py` probes). Pass --output-dir to build into
# scratch (CI compile check) without touching the source tree.
#
# Signs ad-hoc with a stable bundle identifier so macOS TCC attributes the
# location prompt to LOPLocation rather than an unbundled bare binary.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SRC_DIR="${REPO_ROOT}/local_operator/places/macos"
APP_DIR="${SRC_DIR}/LOPLocation.app"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir)
      [[ $# -ge 2 ]] || { echo "--output-dir needs a path" >&2; exit 64; }
      APP_DIR="$2"
      shift 2
      ;;
    *)
      echo "unknown argument: $1" >&2
      exit 64
      ;;
  esac
done

if [[ "$(uname -s)" != "Darwin" ]]; then
  echo "LOPLocation.app can only be assembled on macOS" >&2
  exit 69
fi

mkdir -p "${APP_DIR}/Contents/MacOS"
cp "${SRC_DIR}/LOPLocation-Info.plist" "${APP_DIR}/Contents/Info.plist"

# -swift-version 5 keeps CLLocationManagerDelegate callback isolation simple and
# deterministic across Xcode/Swift 6 toolchain upgrades.
swiftc -O -swift-version 5 \
  "${SRC_DIR}/lop-location.swift" \
  -o "${APP_DIR}/Contents/MacOS/lop-location"
chmod 0755 "${APP_DIR}/Contents/MacOS/lop-location"

if command -v codesign >/dev/null 2>&1; then
  codesign --force --sign - --timestamp=never "${APP_DIR}" >/dev/null 2>&1 || true
fi

printf '%s\n' "${APP_DIR}/Contents/MacOS/lop-location"
