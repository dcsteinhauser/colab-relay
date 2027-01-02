# colab-relay

Headless Google Colab GPU/TPU compute relay for **macOS and Linux** — turns Google's official [`google-colab-cli`](https://github.com/googlecolab/google-colab-cli) into a budget-capped, Slurm-like job queue for AI coding agents and scripts, with MCP tools, an Antigravity plugin, and an optional macOS menu-bar companion app.

> **Disclaimer:** `colab-relay` is an independent open-source project and is **not affiliated with, endorsed by, or sponsored by Google**. You use your own Google account and Colab Compute Units and are responsible for complying with Google Colab's Terms of Service.

---

## Why `colab-relay` Instead of Just Running `colab` CLI?

`google-colab-cli` gives you low-level primitives (`new`, `upload`, `exec`, `stop`). `colab-relay` turns those primitives into a **Slurm-like, budget-capped, fire-and-forget job queue** that AI agents can use safely without babysitting terminals or risking runaway GPU spend.

| Concern | Raw `colab` CLI via Agent | `colab-relay` |
| :--- | :--- | :--- |
| **Spend & GPU guardrails** | An agent can spin up any GPU tier or blow through your monthly quota | Enforces host-side `caps` outside every workspace (`MAX_DAY_CU`, `MAX_BATCH_CU`, reserve floor, exact-GPU matching, `H100` off by default) |
| **Idle VM leaks** | Easy to leave a GPU burning Compute Units if a chat times out, crashes, or gets closed | Guaranteed `colab stop` on completion, timeout, or cancel, plus a periodic orphan reaper |
| **Async agent workflow** | Ties up the chat turn, triggers repeated shell approvals, and risks losing output on timeouts | Submit-and-sleep FIFO queue (`STATE=QUEUED` + slot-aware `HTTP 412` waiting) via MCP or `.colab_relay/outbox/` with 30s incremental `stdout.log` and artifact pulling into `inbox/` |
| **Code sync & secrets** | Manual tar/upload commands and risk of leaking `HF_TOKEN` into shell logs or repos | Automatic repo packaging plus `chmod 600` secret injection scrubbed on the VM right after startup |
| **Busy GPU pools & cold starts** | Manual retry loops fail or stall when `L4`/`A100` pools are congested | Automatic exponential backoff, optional async Public API allocation, and bounded kernel readiness checks |
| **At-a-glance monitoring** | Check terminals manually to see if anything is still running | Unified `status` CLI/MCP plus an optional macOS menu-bar icon showing live CU balance, burn rate, and active VMs |

---

## How It Works

```mermaid
flowchart LR
  subgraph Workspace["Workspace / Agent"]
    Agent["AI Agent (Antigravity, Claude Code, Cursor) or Script"]
    MCP["MCP Server (colab-relay-mcp)"]
    Outbox["Drop-Box (.colab_relay/outbox/)"]
    Inbox["Results (.colab_relay/inbox/batch/)"]
    Agent -->|"tool call"| MCP
    Agent -->|"write batch files"| Outbox
    MCP -->|"enqueue job"| Outbox
  end

  subgraph Host["Host Trust Boundary (~/colab-relay)"]
    Caps["caps (CU limits and GPU policy)"]
    Secrets["secrets.env (chmod 600)"]
    Daemon["colab-relay Daemon (queue, backoff, reaper)"]
    App["macOS Menu-Bar App (optional)"]
    Caps -.->|"enforced by"| Daemon
    Secrets -.->|"whitelisted inject"| Daemon
    Daemon -->|"writes state/LOAD and heartbeat"| App
  end

  subgraph Colab["Ephemeral Google Colab VM"]
    Alloc["Allocate via google-colab-cli or Public API"]
    Worker["Synced repo + worker.py"]
    Stop["Guaranteed colab stop"]
    Alloc --> Worker
    Worker -->|"exit, timeout, or cancel"| Stop
  end

  Outbox -->|"parsed strictly as data"| Daemon
  Daemon -->|"provision GPU or TPU"| Alloc
  Daemon -->|"upload code + scrubbed env"| Worker
  Worker -->|"stream stdout.log + pull_globs every 30s"| Daemon
  Daemon -->|"write STATUS, logs, artifacts"| Inbox
```

1. **Submit**: An agent calls an MCP tool (or writes a `.batch` + `.json` descriptor into `.colab_relay/outbox/`). Nothing placed in `outbox/` is ever executed on your machine.
2. **Admit & Allocate**: The background daemon validates the job against `~/colab-relay/caps` (budget, concurrency, allowed accelerators, and no silent upward GPU escalation), allocates a Colab VM, and backs off automatically if a pool is temporarily full.
3. **Stream & Pull**: Your repo snapshot and whitelisted secrets are uploaded to the VM (and scrubbed from disk on startup). Every 30 seconds, new `stdout.log` bytes, config results, and matched `pull_globs` artifacts are pulled into `.colab_relay/inbox/<batch>/`.
4. **Tear Down**: When the job finishes, hits walltime, or is cancelled, `colab-relay` immediately stops the VM (unless you explicitly opted into a bounded warm pool) and reaps any orphaned `cr_*` sessions.

---

## What You Get

- **Two job modes in one queue**: Run arbitrary training scripts (`write_script_batch` / `colab_relay_submit_script`) or parallel config-array sweeps (`write_batch` / `colab_relay_submit_configs`) that output structured per-config JSON results.
- **Opt-in warm pool for rapid iteration**: Keep a VM warm for a bounded TTL (`keep_warm_sec`, capped by `MAX_IDLE_TTL_SEC`) during back-to-back debug runs, or leave it at `0` (default) for immediate teardown.
- **Zero-dependency multi-client integration**: Works out of the box as an Antigravity plugin, a standard stdio MCP server (Claude Code, Cursor, Codex, etc.), a CLI (`colab-relay`), or a file drop-box (`.colab_relay/`).
- **Cross-platform core + optional macOS app**: The relay daemon and MCP server run on both macOS and Linux; macOS users can also build the lightweight `Colab Relay.app` menu-bar companion with live CU balance, burn rate, and a subtle corner indicator when a VM is active.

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

### Option A: Standalone Antigravity Plugin (self-contained `.zip`)
Download `colab-relay-plugin-v*.zip` from [GitHub Releases](https://github.com/dcsteinhauser/colab-relay/releases) and install it — the release zip bundles the full zero-dependency Python relay & MCP server, so you only need `uv tool install google-colab-cli && colab auth login`.

### Option B: Full Install from Source (CLI + MCP + optional macOS menu-bar app)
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

## Optional: Async Public API Allocation (`PUBLIC_API_PROJECT`)

By default, `colab-relay` allocates VMs through `google-colab-cli`'s synchronous endpoint. When high-demand GPU pools (`L4`, `G4`, `A100`) take longer than ~30 seconds to provision, synchronous requests can time out before allocation completes.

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
