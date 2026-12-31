#!/usr/bin/env python3
"""Portable MCP entrypoint wrapper for the colab-relay Antigravity plugin.

Search order (best-practice self-contained plugin first):
1. Bundled `colab_relay/` right next to this script (standalone release `.zip`).
2. Repo checkout `../src` when loaded directly from the git repo.
3. Installed `colab_relay` package (`uv tool install` / `pip install`).
4. Legacy flat `COLAB_RELAY_HOME` layout.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if os.path.isdir(os.path.join(HERE, "colab_relay")) and HERE not in sys.path:
    sys.path.insert(0, HERE)
else:
    candidate_src = os.path.abspath(os.path.join(HERE, "..", "..", "src"))
    if os.path.isdir(os.path.join(candidate_src, "colab_relay")) and candidate_src not in sys.path:
        sys.path.insert(0, candidate_src)

try:
    from colab_relay.mcp_server import main
except ImportError:
    relay_home = os.path.abspath(os.environ.get("COLAB_RELAY_HOME", os.path.expanduser("~/colab-relay")))
    if relay_home not in sys.path:
        sys.path.insert(0, relay_home)
    lib_dir = os.path.join(relay_home, "lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    from colab_relay_mcp import main  # type: ignore  # noqa: E402

if __name__ == "__main__":
    main()
