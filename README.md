# colab-relay

Headless Google Colab GPU/TPU compute relay for **macOS and Linux** — wraps Google's official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) with hard Compute Unit (CU) caps, async Public API allocation, MCP tools, an Antigravity plugin, and an optional macOS menu-bar companion app.

> **Disclaimer:** `colab-relay` is an independent open-source project and is **not affiliated with, endorsed by, or sponsored by Google**. You use your own Google account and Colab Compute Units and are responsible for complying with Google Colab's Terms of Service.

---

## Features

- **Trust boundary outside agent workspaces (`~/colab-relay/caps`)**: Enforces `MIN_ACCOUNT_CU_RESERVE`, `MAX_BATCH_CU`, `MAX_DAY_CU`, `MAX_ROLLING_30D_CU`, `MAX_CONCURRENT_VMS`, `MAX_TIME`, and `ALLOWED_ACCELERATORS` across all linked projects.
- **No silent upward GPU escalation**: `ALLOW_HIGHER_TIER_FALLBACK=0` by default — requesting `L4` sticks strictly to `L4` (or optional same/lower-tier fallbacks like `T4`) and never escalates to `G4`/`A100`/`H100`. `H100` is excluded from `ALLOWED_ACCELERATORS` by default.
- **Async Public API allocation (opt-in) + tunnel fallback**: Setting `PUBLIC_API_PROJECT` uses `POST /v1beta/runtimes` + `:wait` polling so `>30s` `L4`/`A100` allocations succeed reliably instead of hitting the synchronous edge timeout. Falls back cleanly to standard `colab` tunnel mode when unset.
- **Bounded kernel warmup & guaranteed teardown**: Pre-warms cold Colab kernels with explicit timeouts, streams `stdout.log` every 30s, pulls matched artifacts safely (path-traversal guarded), runs `colab stop` immediately on completion/timeout/cancel, and reaps orphaned `cr_*` sessions every cycle.
- **Standard stdio MCP server + Antigravity plugin**: Zero third-party Python dependencies. Works with Antigravity, Claude Code, Cursor, Codex, or standalone CLI / drop-box queues.

---

## Prerequisites

1. Python 3.10+
2. [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) installed and authenticated:
   ```bash
   uv tool install google-colab-cli
   colab auth login
   ```
3. *(Optional)* `tmux` for persistent background daemon sessions.
4. *(Optional, macOS menu-bar app)* Xcode Command Line Tools (`swiftc`) and `uv`.

---

## Quick Start

```bash
git clone https://github.com/dcsteinhauser/colab-relay.git
cd colab-relay
bash install.sh
```

What `install.sh` does:
- Installs the `colab-relay` and `colab-relay-mcp` CLI entrypoints (via `uv tool install`, with `pip` fallback).
- Runs `colab-relay init` to initialize `~/colab-relay` (or `$COLAB_RELAY_HOME`) with safe default `caps` (`chmod 600`) and `secrets.env.example`.
- On macOS with `swiftc`, builds `~/Applications/Colab Relay.app` (skip with `--no-app`).
- Installs the Antigravity plugin from `./plugin` via `agy plugin install ./plugin` (or copies to `~/.gemini/config/plugins/colab-relay` if `agy` is unavailable).

Verify your setup:

```bash
colab-relay doctor
colab-relay link /path/to/your/repo myproj --default-gpu L4
colab-relay start-daemon
colab-relay status
```

---

## Optional: Reliable `L4` / `A100` Allocation (`PUBLIC_API_PROJECT`)

By default, `colab-relay` uses `colab`'s standard synchronous `/tun/m/assign` endpoint. On busy pools (`L4`, `G4`, `A100`), synchronous requests can time out at ~30s with opaque `HTTP 503` responses.

To enable async long-running allocation (`POST /v1beta/runtimes` + `:wait`):
1. Pick or create a GCP project you own and enable `colaboratory.googleapis.com`.
2. Add its ID to `~/colab-relay/caps`:
   ```ini
   PUBLIC_API_PROJECT=your-gcp-project-id
   ```
3. Run `colab-relay doctor` to confirm the endpoint is reachable.

---

## Using with Other MCP Clients (Claude Code, Cursor, etc.)

Add to your client's MCP configuration:

```json
{
  "mcpServers": {
    "colab-relay": {
      "command": "colab-relay-mcp"
    }
  }
}
```

Or invoke directly from a checkout without installing globally:

```json
{
  "mcpServers": {
    "colab-relay": {
      "command": "python3",
      "args": ["/path/to/colab-relay/plugin/scripts/colab_relay_mcp.py"]
    }
  }
}
```

---

## Drop-Box Interface (`.colab_relay/`)

Linked repositories receive `.colab_relay/make_batch.py` and `.colab_relay/pack.py`:

```python
from make_batch import write_script_batch, write_batch

write_script_batch(
    "train_01",
    command=["python3", "train.py", "--epochs", "10"],
    time="02:00:00",
    gpu="L4",
    pull_globs=["outputs/**/*.json"],
    keep_warm_sec=0,
)
```

Results stream into `.colab_relay/inbox/<batch>/` (`STATUS`, `stdout.log`, `artifacts/`).

---

## Optional Shared Secrets

Copy `~/colab-relay/secrets.env.example` to `~/colab-relay/secrets.env` (`chmod 600`) to inject whitelisted variables (`HF_TOKEN`, `HUGGING_FACE_HUB_TOKEN`, `WANDB_API_KEY`) into remote workers. Values are scrubbed from `job_spec.json` on the VM after worker startup and are never written to logs.

---

## License

MIT — see [LICENSE](LICENSE).
