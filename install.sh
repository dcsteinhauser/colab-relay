#!/usr/bin/env bash
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_APP=1
INSTALL_PLUGIN=1

for arg in "$@"; do
  case "$arg" in
    --no-app) BUILD_APP=0 ;;
    --no-plugin) INSTALL_PLUGIN=0 ;;
    -h|--help)
      echo "Usage: bash install.sh [--no-app] [--no-plugin]"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 1
      ;;
  esac
done

echo "==> Installing colab-relay CLI & MCP server"
if command -v uv >/dev/null 2>&1; then
  uv tool install --force --editable "$REPO_DIR"
elif command -v pip3 >/dev/null 2>&1; then
  pip3 install --user -e "$REPO_DIR"
else
  echo "Error: neither uv nor pip3 found. Install Python 3.10+ and uv first." >&2
  exit 1
fi

echo "==> Initializing relay home (${COLAB_RELAY_HOME:-$HOME/colab-relay})"
if command -v colab-relay >/dev/null 2>&1; then
  colab-relay init
else
  python3 -m colab_relay.relay init
fi

if [[ "$BUILD_APP" -eq 1 && "$(uname -s)" == "Darwin" ]] && command -v swiftc >/dev/null 2>&1; then
  echo "==> Building optional macOS menu-bar app (~/Applications/Colab Relay.app)"
  bash "$REPO_DIR/macos-app/build.sh"
fi

if [[ "$INSTALL_PLUGIN" -eq 1 ]]; then
  echo "==> Installing self-contained Antigravity plugin"
  STAGE="$(mktemp -d)"
  trap 'rm -rf "$STAGE"' EXIT
  cp -R "$REPO_DIR/plugin/." "$STAGE/"
  rm -rf "$STAGE/scripts/colab_relay"
  cp -R "$REPO_DIR/src/colab_relay" "$STAGE/scripts/colab_relay"
  find "$STAGE" \( -name '__pycache__' -o -name '*.pyc' -o -name '.DS_Store' \) -exec rm -rf {} +

  DEST="$HOME/.gemini/config/plugins/colab-relay"
  if command -v agy >/dev/null 2>&1; then
    rm -rf "$DEST"
    if ! agy plugin install "$STAGE"; then
      echo "Falling back to direct plugin copy at $DEST"
      mkdir -p "$HOME/.gemini/config/plugins"
      rm -rf "$DEST"
      cp -R "$STAGE" "$DEST"
    fi
  else
    mkdir -p "$HOME/.gemini/config/plugins"
    rm -rf "$DEST"
    cp -R "$STAGE" "$DEST"
    echo "Copied plugin to $DEST (install agy CLI to manage via 'agy plugin install')."
  fi
fi

echo ""
echo "Done! Next step: run 'colab-relay doctor' (and 'colab auth login' if not yet signed in)."
