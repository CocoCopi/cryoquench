#!/bin/sh
# CryoQuench install script (POSIX sh — runs under dash/busybox).
# Builds the C tensor core and places the framework where corros can adopt it.
set -e

PREFIX="${PREFIX:-$HOME/cryoquench}"
CORROS_BIN="$(command -v corros || true)"

echo "==> CryoQuench install"
echo "    prefix: $PREFIX"

if [ -z "$CORROS_BIN" ]; then
    echo "==> corros not found — installing it first (one line, builds from source)"
    curl -fsSL https://raw.githubusercontent.com/CocoCopi/corros/main/install.sh | sh
    CORROS_BIN="$(command -v corros || true)"
    if [ -z "$CORROS_BIN" ]; then
        echo "ERROR: corros still not on PATH. Install it, then re-run this script."
        exit 1
    fi
fi
echo "    corros: $CORROS_BIN"

mkdir -p "$PREFIX"
cd "$PREFIX"

# grab the sources
if [ -d "$PREFIX/.git" ]; then
    git pull --quiet 2>/dev/null || true
else
    git clone --quiet https://github.com/CocoCopi/cryoquench.git . 2>/dev/null || true
fi
# fallback: if no git/network, copy from a local checkout if one exists
if [ ! -f "$PREFIX/core/quench_core.c" ] && [ -f /sdcard/Projects/TensorFlow/core/quench_core.c ]; then
    cp -r /sdcard/Projects/TensorFlow/core /sdcard/Projects/TensorFlow/src \
          /sdcard/Projects/TensorFlow/examples /sdcard/Projects/TensorFlow/tests \
          /sdcard/Projects/TensorFlow/README.md /sdcard/Projects/TensorFlow/LICENSE "$PREFIX/" 2>/dev/null || true
fi
if [ ! -f "$PREFIX/core/quench_core.c" ]; then
    echo "ERROR: could not fetch CryoQuench sources (no network / no local copy)."
    exit 1
fi

# build the C core
echo "==> building the C tensor core (cc -O3)"
cc -O3 -shared -fPIC -pthread -o "$PREFIX/core/libquench_core.so" "$PREFIX/core/quench_core.c" -lm

# make `quench.cro` adoptable from anywhere: also drop it next to corros' src
CORROS_DIR="$(dirname "$(readlink -f "$CORROS_BIN" 2>/dev/null || echo "$CORROS_BIN")")"
if [ -d "$CORROS_DIR/src" ]; then
    cp "$PREFIX/src/quench.cro" "$CORROS_DIR/src/quench.cro" 2>/dev/null || true
    echo "    quench.cro copied to $CORROS_DIR/src/"
fi

echo ""
echo "==> done. Run an example:"
echo "    corros $PREFIX/examples/xor.cro"
