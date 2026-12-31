#!/usr/bin/env bash
# Build a self-contained Antigravity plugin zip for colab-relay (includes src/colab_relay/),
# validate it strictly with `agy plugin validate --strict`, and smoke-test MCP standalone.
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(python3 -c "import json; print(json.load(open('$REPO_DIR/plugin/plugin.json'))['version'])")"
DIST_DIR="$REPO_DIR/dist"
OUT_ZIP="$DIST_DIR/colab-relay-plugin-v${VERSION}.zip"

mkdir -p "$DIST_DIR"
STAGE="$(mktemp -d)"
UNZIP_TEST="$(mktemp -d)"
TMP_HOME="$(mktemp -d)"
trap 'rm -rf "$STAGE" "$UNZIP_TEST" "$TMP_HOME"' EXIT

cp -R "$REPO_DIR/plugin/." "$STAGE/"
rm -rf "$STAGE/scripts/colab_relay"
cp -R "$REPO_DIR/src/colab_relay" "$STAGE/scripts/colab_relay"
find "$STAGE" \( -name '__pycache__' -o -name '*.pyc' -o -name '.DS_Store' \) -exec rm -rf {} +

rm -f "$OUT_ZIP"
(cd "$STAGE" && zip -qr "$OUT_ZIP" .)

echo "==> Built $OUT_ZIP ($(wc -c < "$OUT_ZIP" | tr -d ' ') bytes)"
agy plugin validate --strict "$OUT_ZIP"

echo "==> Standalone MCP smoke test (no PYTHONPATH, fresh COLAB_RELAY_HOME)"
unzip -q "$OUT_ZIP" -d "$UNZIP_TEST"
OUT="$(printf '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2024-11-05"}}\n{"jsonrpc":"2.0","id":2,"method":"tools/list","params":{}}\n' \
  | env -i PATH="$PATH" HOME="$HOME" COLAB_RELAY_HOME="$TMP_HOME" python3 "$UNZIP_TEST/scripts/colab_relay_mcp.py")"
echo "$OUT" | grep -q '"serverInfo":{"name":"colab-relay","version":"'"$VERSION"'"'
echo "$OUT" | grep -q '"colab_relay_submit_script"'
echo "Standalone MCP smoke test PASSED."
