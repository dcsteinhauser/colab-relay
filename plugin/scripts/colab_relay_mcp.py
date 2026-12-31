#!/usr/bin/env python3
"""Portable MCP entrypoint wrapper for the colab-relay Antigravity plugin.

Works whether colab-relay is installed as a Python package (`uv tool install` / `pip install`),
invoked directly from a repo checkout (`../src`), or pointed at a legacy `COLAB_RELAY_HOME`.
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CANDIDATE_SRC = os.path.abspath(os.path.join(HERE, "..", "..", "src"))
if os.path.isdir(os.path.join(CANDIDATE_SRC, "colab_relay")) and CANDIDATE_SRC not in sys.path:
    sys.path.insert(0, CANDIDATE_SRC)

try:
    from colab_relay.mcp_server import main
except ImportError:
    relay_home = os.path.abspath(os.environ.get("COLAB_RELAY_HOME", os.path.expanduser("~/colab-relay")))
    if relay_home not in sys.path:
        sys.path.insert(0, relay_home)
    lib_dir = os.path.join(relay_home, "lib")
    if lib_dir not in sys.path:
        sys.path.insert(0, lib_dir)
    # Legacy flat layout fallback
    from colab_relay_mcp import main  # type: ignore  # noqa: E402

if __name__ == "__main__":
    main()
