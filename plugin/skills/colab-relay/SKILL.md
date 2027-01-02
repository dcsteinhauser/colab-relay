---
name: colab-relay
description: Submit, monitor, and manage headless Google Colab GPU/TPU compute jobs via colab-relay (MCP tools or .colab_relay/ drop-box) using your monthly Colab Compute Units without opening a browser. Activate whenever running experiments, training scripts, or config sweeps on Google Colab.
---

# Colab Compute Relay (`colab-relay`)

Use `colab-relay` to run GPU/TPU/CPU jobs headlessly on Google Colab (`L4`, `G4`, `T4`, `A100`, `V5E1`, `V6E1`) with hard Compute Unit (CU) caps, optional same/lower-tier GPU fallback (`gpu_fallback`), `outbox/` & `inbox/` queues, shared secret injection (`~/colab-relay/secrets.env`), incremental `stdout.log` streaming, opt-in warm-pool VM reuse, and **guaranteed `colab stop` teardown**.

**Never drive a browser tab to run Colab compute** unless explicitly testing a notebook UI widget.

---

## 1. Two Interfaces, One Queue

Both interfaces read and write the exact same `~/colab-relay` (or `$COLAB_RELAY_HOME`) state:

### A. MCP Tools (works from any chat or unlinked workspace)
Load schemas from the `colab-relay` MCP server and call via `call_mcp_tool`:
- `colab_relay_status`: Check daemon liveness, live Google account CU balance & hourly burn rate, `ELIGIBLE_GPUS`, `SECRETS_LOADED`, rolling 24h/30d relay CU usage vs. `~/colab-relay/caps`, warm-pool VMs, and linked projects.
- `colab_relay_link_project`: Link a repository into `~/colab-relay/projects/<id>` and install `.colab_relay/make_batch.py` + `pack.py`.
- `colab_relay_submit_script`: Run a command or training script in the synced repo root on Colab (sticks strictly to the requested `gpu` by default; optional `gpu_fallback` allows same/lower-tier fallbacks such as `["T4"]`). You can freely submit multiple batches upfront — extra runs enter `STATE=QUEUED` (`QUEUE_POS=1, 2, ...`) and drain strictly FIFO as VM slots free up. Auto-starts & wakes the background daemon.
- `colab_relay_submit_configs`: Run a config-array sweep (`[{id, module, fn, kwargs}, ...]`). Multiple batches can be enqueued upfront for automatic FIFO execution.
- `colab_relay_batch_status`: Read `STATUS` (including `STATE=QUEUED`/`RUNNING`/`DONE`/`HELD_*`, `QUEUE_POS`, `REQUESTED_ACCELERATOR` vs actual `ACCELERATOR`, and any slot-wait or backoff `REASON`), completed/failed counts, `artifacts/`, `FAIL_SAMPLE.txt`, and tail `stdout.log`.
- `colab_relay_retry_batch`: Reset exponential allocation backoff or `HELD_CAPACITY` on a pending batch and retry immediately (e.g., right after closing an external browser session).
- `colab_relay_cancel`: Kill a running/held batch and immediately `colab stop` its VM.
- `colab_relay_stop_warm`: Immediately tear down idle warm-pool VMs once an iterative debug session ends.

### B. File Drop-Box (inside linked repos)
Every linked repo contains `.colab_relay/`:
- `state/LOAD` & `state/heartbeat`: Global CU balance, `ELIGIBLE_GPUS`, `SECRETS_LOADED`, active VMs, and caps.
- `make_batch.py` & `pack.py`:
  ```python
  from make_batch import write_batch, write_script_batch

  # Mode 1: Config-array sweep
  write_batch(
      "sweep_01",
      configs,
      per_task=10,
      time="01:30:00",
      gpu="L4",
      gpu_fallback=["T4"],  # optional lower-tier fallback for lightweight jobs
  )

  # Mode 2: Standalone GPU training script (unattended headless pattern)
  write_script_batch(
      "train_01",
      command=["python3", "scripts/train.py", "--steps", "50000"],
      time="03:00:00",
      gpu="L4",  # sticks strictly to L4 and retries L4 with backoff
      env={"TORCH_COMPILE_DISABLE": "1", "MPLBACKEND": "Agg"},
      mount_drive=False,
      pull_globs=["outputs/**/*.json", "outputs/**/*.jsonl"],
      keep_warm_sec=0,
  )
  ```
- Results stream into `.colab_relay/inbox/<batch>/` (`STATUS`, `stdout.log`, `<id>.json`, `<id>.err.json`, `FAIL_SAMPLE.txt`, `artifacts/`).

---

## 2. Critical Colab Headless Architecture Facts

1. **Google Drive (`dfs_ephemeral`) & `google.colab.userdata` Do NOT Work Headlessly on Fresh VMs:**
   - Colab's `drive.mount('/content/drive')` and `google.colab.userdata.get(...)` require an interactive browser UI ceremony on **every newly allocated VM**.
   - **Standard unattended workflow:** Leave `mount_drive=False` (default), pull metrics/JSONs/checkpoints up to `MAX_ARTIFACT_MB` (250 MB) via `pull_globs` into `.colab_relay/inbox/<batch>/artifacts/`.
2. **Shared Headless Secrets (`~/colab-relay/secrets.env`):**
   - Store `HF_TOKEN=...` (and optional `WANDB_API_KEY=...`) once in `~/colab-relay/secrets.env` (`chmod 600`, outside all git repos).
   - `colab-relay` injects whitelisted keys (`SECRETS_ENV_WHITELIST` in `~/colab-relay/caps`) into every remote worker and scrubs them from `job_spec.json` on disk immediately after startup. Check `SECRETS_LOADED` in `state/LOAD` without ever reading or printing the secret.
3. **Fire-and-Forget FIFO Queueing & Slot-Aware `HTTP 412` Handling (`v0.1.3+`):**
   - `MAX_CONCURRENT_VMS=1` is the default (matching Colab's typical 1-GPU concurrency limit). **You can freely enqueue an entire suite of experiments upfront** without waiting for the running job to finish.
   - Waiting jobs stay in **`STATE=QUEUED`** (with `QUEUE_POS=1, 2, ...`, `ELAPSED_S=0.0`), make zero allocation calls while a VM slot is busy, and start automatically in strict FIFO order the moment the active VM finishes.
   - If an external browser Colab session (or a higher `MAX_CONCURRENT_VMS` cap) triggers **`HTTP 412` (`TOO_MANY_ACTIVE_RUNTIMES`)** while another session is live, `colab-relay` parks the batch in `STATE=QUEUED` without burning `launch_attempts` or entering `HELD_CAPACITY`, and automatically resumes as soon as `list_assignments()` sees a session end.
   - Batches whose worst-case CU bound exceeds the remaining `MAX_DAY_CU` wait in `HELD_CAP` and auto-promote to `QUEUED` -> `RUNNING` as earlier runs finish and release unused reserved CU.
4. **GPU Capacity Shortages (`HTTP 503` / `NO_RUNTIMES`) & No-Escalation Policy:**
   - High-tier Colab pools (`L4`, `G4`, `A100`) periodically return `NO_RUNTIMES` / `HTTP 503` during peak hours even when `T4` allocates in a few seconds.
   - **Never fall back to a higher-cost GPU tier.** By default, omit `gpu_fallback` so `colab-relay` sticks strictly to the requested GPU and retries that same GPU with exponential backoff. `~/colab-relay/caps` enforces `ALLOW_HIGHER_TIER_FALLBACK=0` at the host trust boundary (and omits `H100` from `ALLOWED_ACCELERATORS`).
   - Only pass same-or-lower-tier fallbacks (e.g. `gpu_fallback=["T4"]`) for lightweight jobs that fit in `T4` Standard's ~12.7 GiB RAM.
   - If the requested pool is genuinely exhausted (`NO_RUNTIMES` / `503`), `colab-relay` backs off exponentially (`30s -> 60s -> 120s -> 240s -> 300s`, up to `MAX_LAUNCH_ATTEMPTS=12` -> `HELD_CAPACITY`).

---

## 3. Token-Efficient Async Waiting & CU Hygiene

- **Submit Suites Upfront**: When running multiple sequential experiments (e.g., ablations or seeds), submit all batches at once so they drain back-to-back automatically in `STATE=QUEUED` FIFO order with zero idle gaps between runs.
- **Startup Check (~45s)**: After submitting, set one `schedule` timer (`DurationSeconds: 45`) and end your turn. On wakeup, call `colab_relay_batch_status` (or `colab_relay_status` for a multi-batch queue) to confirm the lead batch is `STATE=RUNNING` and trailing batches are `STATE=QUEUED`, and check `stdout.log`.
- **Zero-Token Long Wait**: Never poll in a loop. Use `schedule` timers sized to ~50–80% of expected runtime (or to when the lead batch + queued batches are expected to finish).
- **Ephemeral by default (`keep_warm_sec=0`)**: Leave `keep_warm_sec=0` so `colab stop` runs immediately on exit. Only set `keep_warm_sec=600` during active back-to-back debug loops, and call `colab_relay_stop_warm` when done.

---

## 4. Result Freshness & Inbox Hygiene

- **Address batches by exact name:** Treat `.colab_relay/inbox/` as a per-batch receipt area. Never blindly glob across `inbox/*/` — you may pick up an older abandoned run.
- **Check freshness before trusting results:** Verify `STATE=DONE`, `UPDATED=`, and `age_hours` / `stale` (`colab_relay_status` splits `active_batches` from `recent_batches` and hides completed runs older than 7 days unless `include_old=true`).
- **Promote keeper outputs:** Copy final metrics/artifacts you intend to keep out of `inbox/<batch>/artifacts/` into your repo's own `outputs/` or `results/` folder.
