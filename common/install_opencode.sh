#!/bin/bash
# Install the opencode CLI (prebuilt release binary) into $LLM_ENV/opencode.
# Detects OS (linux/darwin) and architecture (x64/arm64) automatically.
#
# Requires LLM_ENV to be set (source your machine's env.sh first).
set -euo pipefail

: "${LLM_ENV:?LLM_ENV is unset. Source machines/<site>/env.sh first.}"
OPENCODE_REF=${OPENCODE_REF:-v2.4.5}
PREFIX="$LLM_ENV/opencode"

if [ -x "$PREFIX/bin/opencode" ] && [ "$(cat "$PREFIX/REF" 2>/dev/null)" = "$OPENCODE_REF" ]; then
    echo "opencode $OPENCODE_REF already installed at $PREFIX; skipping."
    echo "(delete $PREFIX to force a reinstall)"
    exit 0
fi

OS=$(uname -s | tr '[:upper:]' '[:lower:]')
ARCH=$(uname -m)
case "$ARCH" in
    x86_64|amd64) ARCH=x64 ;;
    aarch64|arm64) ARCH=arm64 ;;
    *) echo "Unsupported architecture: $ARCH" >&2; exit 1 ;;
esac

case "$OS" in
    linux)  EXT=tar.gz ;;
    darwin) EXT=zip ;;
    *) echo "Unsupported OS: $OS" >&2; exit 1 ;;
esac

ASSET="opencode-${OS}-${ARCH}.${EXT}"
URL="https://github.com/anomalyco/opencode/releases/download/${OPENCODE_REF}/${ASSET}"

mkdir -p "$PREFIX/bin"
TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

echo "Installing opencode $OPENCODE_REF ($ASSET) into $PREFIX ..."
curl -fsSL -o "$TMP/$ASSET" "$URL"
if [ "$EXT" = tar.gz ]; then
    tar xzf "$TMP/$ASSET" -C "$PREFIX/bin"
else
    unzip -qo "$TMP/$ASSET" -d "$PREFIX/bin"
fi
chmod +x "$PREFIX/bin/opencode"
echo "$OPENCODE_REF" > "$PREFIX/REF"
"$PREFIX/bin/opencode" --version
