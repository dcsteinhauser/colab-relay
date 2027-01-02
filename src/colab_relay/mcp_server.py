#!/usr/bin/env python3
"""Stdio MCP Server for colab-relay (zero third-party dependencies).

Supports both standard MCP newline-delimited JSON-RPC 2.0 and Content-Length framing.
"""
import datetime
import json
import os
import sys
import time
import traceback

RELAY_HOME = os.path.abspath(os.environ.get("COLAB_RELAY_HOME", os.path.expanduser("~/colab-relay")))

try:
    from colab_relay import relay as relay_mod
    from colab_relay.lib import make_batch
except ImportError:
    if RELAY_HOME not in sys.path:
        sys.path.insert(0, RELAY_HOME)
    LIB_DIR = os.path.join(RELAY_HOME, "lib")
    if LIB_DIR not in sys.path:
        sys.path.insert(0, LIB_DIR)
    import make_batch  # noqa: E402
    import relay as relay_mod  # noqa: E402


TOOLS = [
    {
        "name": "colab_relay_status",
        "description": "Get colab-relay daemon status, live Google Colab Compute Unit balance & burn rate, ELIGIBLE_GPUS, SECRETS_LOADED, DRIVE_MOUNT_MODE, rolling 24h/30d CU caps, warm-pool VMs, linked projects, and recent batches.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "refresh_live": {
                    "type": "boolean",
                    "description": "Run a live cycle/usage poll now instead of reading cached state/LOAD (default false).",
                },
                "include_old": {
                    "type": "boolean",
                    "description": "Include completed batches older than 7 days in recent_batches (default false).",
                },
            },
        },
    },
    {
        "name": "colab_relay_submit_script",
        "description": "Submit a headless GPU/TPU/CPU command or training script to colab-relay. You can enqueue multiple batches upfront without waiting for the active VM to finish — extra batches enter STATE=QUEUED (with QUEUE_POS) and drain strictly FIFO as VM slots free up without triggering HTTP 412 failures. Syncs the linked project code (or runs in default workspace), injects whitelisted ~/colab-relay/secrets.env vars, sticks strictly to the requested gpu by default (optional same/lower-tier gpu_fallback only; higher-tier fallback is blocked by ALLOW_HIGHER_TIER_FALLBACK=0), streams stdout.log every 30s, pulls matched artifacts, and guarantees VM teardown.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Unique batch name ([A-Za-z0-9_-]{1,64})."},
                "command": {
                    "oneOf": [
                        {"type": "string"},
                        {"type": "array", "items": {"type": "string"}},
                    ],
                    "description": "Shell command string or argv list executed in the synced repo root on the Colab VM.",
                },
                "project": {
                    "type": "string",
                    "description": "Linked project ID (defaults to 'default' ad-hoc workspace if omitted).",
                },
                "gpu": {
                    "type": "string",
                    "description": "Primary accelerator: CPU, T4, L4 (default), G4, A100, H100.",
                },
                "gpu_fallback": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional same-or-lower-tier fallback accelerators tried on capacity errors, e.g. ['T4'] for lightweight jobs. Defaults to empty (sticks strictly to primary gpu). Higher-tier fallbacks are blocked by ALLOW_HIGHER_TIER_FALLBACK=0 in ~/colab-relay/caps.",
                },
                "tpu": {
                    "type": "string",
                    "description": "Optional TPU: V5E1 or V6E1 (overrides gpu).",
                },
                "high_mem": {"type": "boolean", "description": "Request High-RAM VM shape for primary accelerator."},
                "time": {
                    "type": "string",
                    "description": "Hard walltime HH:MM:SS (default '02:00:00'). VM is stopped if exceeded.",
                },
                "env": {
                    "type": "object",
                    "additionalProperties": {"type": "string"},
                    "description": "Environment variables set in the remote worker (merged on top of ~/colab-relay/secrets.env).",
                },
                "mount_drive": {
                    "type": "boolean",
                    "description": "Explicitly enable/disable Google Drive mount (omit to inherit project default, which should be false for unattended headless runs because Colab dfs_ephemeral requires browser UI consent on every fresh VM).",
                },
                "keep_warm_sec": {
                    "type": "integer",
                    "description": "Seconds to keep VM warm after completion for rapid iteration (default 0 = immediate colab stop; capped by MAX_IDLE_TTL_SEC).",
                },
                "pull_globs": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Repo-relative globs downloaded to inbox/<name>/artifacts/ on completion (up to MAX_ARTIFACT_MB).",
                },
                "pip_packages": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Python packages installed on the VM (cached across warm-pool runs).",
                },
                "setup_commands": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Shell setup commands run once per VM hash before the main command.",
                },
                "workdir": {"type": "string", "description": "Optional subdirectory inside the repo root."},
                "auto_start_daemon": {
                    "type": "boolean",
                    "description": "Auto-start the colab-relay background daemon if not running (default true).",
                },
            },
            "required": ["name", "command"],
        },
    },
    {
        "name": "colab_relay_submit_configs",
        "description": "Submit an eth-euler-relay compatible config-array batch ({id, module, fn, kwargs}) to a linked project. Multiple batches can be queued upfront (STATE=QUEUED, FIFO drain as VM slots free up). Sticks strictly to the requested gpu by default; optional same/lower-tier gpu_fallback only (higher-tier fallback is blocked by ALLOW_HIGHER_TIER_FALLBACK=0).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Unique batch name ([A-Za-z0-9_-]{1,64})."},
                "project": {"type": "string", "description": "Linked project ID."},
                "configs": {
                    "type": "array",
                    "items": {"type": "object"},
                    "description": "List of {'id': str, 'module': 'rel/path.py', 'fn': str, 'kwargs': dict}.",
                },
                "per_task": {"type": "integer", "description": "Configs per Colab VM task (defaults to all on 1 VM)."},
                "time": {"type": "string", "description": "Walltime HH:MM:SS (default '01:00:00')."},
                "gpu": {"type": "string", "description": "CPU, T4, L4, G4, A100, etc. (default 'L4')."},
                "gpu_fallback": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Optional same-or-lower-tier fallback accelerators tried on capacity errors, e.g. ['T4']. Defaults to empty (sticks strictly to primary gpu). Higher-tier fallbacks are blocked by ALLOW_HIGHER_TIER_FALLBACK=0 in ~/colab-relay/caps.",
                },
                "tpu": {"type": "string"},
                "high_mem": {"type": "boolean"},
                "mount_drive": {"type": "boolean"},
                "keep_warm_sec": {"type": "integer"},
                "pip_packages": {"type": "array", "items": {"type": "string"}},
                "setup_commands": {"type": "array", "items": {"type": "string"}},
                "auto_start_daemon": {"type": "boolean"},
            },
            "required": ["name", "project", "configs"],
        },
    },
    {
        "name": "colab_relay_batch_status",
        "description": "Inspect a batch's STATUS (including STATE=QUEUED/RUNNING/DONE/FAILED/HELD_*, QUEUE_POS, REQUESTED_ACCELERATOR vs actual ACCELERATOR, and any backoff/slot-wait REASON), completed/failed counts, artifacts, FAIL_SAMPLE.txt, and recent stdout.log lines.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Batch name."},
                "project": {"type": "string", "description": "Project ID (auto-detected across linked projects if omitted)."},
                "tail_lines": {"type": "integer", "description": "Number of trailing stdout.log lines to return (default 60)."},
                "include_errors": {"type": "boolean", "description": "Include FAIL_SAMPLE.txt if present (default true)."},
                "max_artifacts": {"type": "integer", "description": "Maximum artifact paths to list (default 50, max 500)."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "colab_relay_retry_batch",
        "description": "Reset exponential allocation backoff or HELD_CAPACITY on a pending batch and wake the daemon to retry allocation immediately.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Batch name to retry immediately."},
                "project": {"type": "string", "description": "Optional project ID."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "colab_relay_cancel",
        "description": "Cancel a running or held batch and immediately stop its Colab VM to halt Compute Unit burn.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "name": {"type": "string", "description": "Batch name to cancel."},
                "project": {"type": "string", "description": "Optional project ID."},
            },
            "required": ["name"],
        },
    },
    {
        "name": "colab_relay_link_project",
        "description": "Link a local repository into ~/colab-relay/projects/<id> and install .colab_relay/ helpers (make_batch.py, pack.py).",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project_path": {"type": "string", "description": "Absolute path to local project repository."},
                "project_id": {"type": "string", "description": "Short slug (defaults to directory basename)."},
                "default_gpu": {"type": "string", "description": "Default GPU for this project (default 'L4')."},
                "mount_drive": {"type": "boolean", "description": "Default MOUNT_DRIVE setting (keep false for headless runs)."},
                "setup_script": {"type": "string", "description": "Optional repo-relative setup script (e.g. 'colab_setup.sh')."},
            },
            "required": ["project_path"],
        },
    },
    {
        "name": "colab_relay_stop_warm",
        "description": "Immediately stop idle warm-pool Colab VMs so zero Compute Units are spent waiting for TTL expiry.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "project": {"type": "string", "description": "Optional project ID; omit to stop all warm-pool VMs."}
            },
        },
    },
]


def _resolve_project(r, project_id=None, batch_name=None):
    projects = {p["id"]: p for p in r.list_projects()}
    if project_id:
        if project_id not in projects:
            raise ValueError(f"Unknown project {project_id!r}. Linked: {sorted(projects.keys())}")
        return projects[project_id]
    if batch_name:
        for p in projects.values():
            if os.path.isdir(os.path.join(p["dir"], "inbox", batch_name)) or os.path.isfile(
                os.path.join(p["dir"], "outbox", f"{batch_name}.batch")
            ):
                return p
    return projects["default"]


def _tail_file(path, n_lines=60):
    if not os.path.isfile(path):
        return ""
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        lines = f.readlines()
    return "".join(lines[-max(1, n_lines) :])


def _handle_tool(name, args):
    r = relay_mod.Relay(RELAY_HOME)
    args = args or {}

    if name == "colab_relay_status":
        return r.status_dict(
            refresh=bool(args.get("refresh_live", False)),
            include_old=bool(args.get("include_old", False)),
        )

    if name == "colab_relay_link_project":
        return r.link_project(
            args["project_path"],
            project_id=args.get("project_id"),
            default_gpu=args.get("default_gpu", "L4"),
            mount_drive=bool(args.get("mount_drive", False)),
            setup_script=args.get("setup_script", ""),
        )

    if name == "colab_relay_submit_script":
        proj = _resolve_project(r, args.get("project", "default"))
        outbox = os.path.join(proj["dir"], "outbox")
        bname = args["name"]
        if os.path.exists(os.path.join(outbox, f"{bname}.batch")) or os.path.exists(
            os.path.join(proj["dir"], "inbox", bname, "STATUS")
        ):
            raise ValueError(f"Batch {proj['id']}/{bname} already exists; pick a fresh batch name.")
        md_arg = args["mount_drive"] if "mount_drive" in args and args["mount_drive"] is not None else None
        meta = make_batch.write_script_batch(
            name=bname,
            command=args["command"],
            time=args.get("time", "02:00:00"),
            gpu=args.get("gpu", proj["default_gpu"] or "L4"),
            gpu_fallback=args.get("gpu_fallback"),
            tpu=args.get("tpu"),
            high_mem=bool(args.get("high_mem", False)),
            env=args.get("env"),
            mount_drive=md_arg,
            keep_warm_sec=int(args.get("keep_warm_sec", 0)),
            pull_globs=args.get("pull_globs"),
            pip_packages=args.get("pip_packages"),
            setup_commands=args.get("setup_commands"),
            workdir=args.get("workdir"),
            outbox=outbox,
        )
        daemon_info = None
        if args.get("auto_start_daemon", True):
            daemon_info = r.start_daemon()
        r.wake_daemon()
        return {
            "submitted": True,
            "project": proj["id"],
            "batch": bname,
            "inbox_dir": os.path.join(proj["dir"], "inbox", bname),
            "daemon": daemon_info,
            "next_step_hint": "Schedule a 45s timer once to confirm STATE=RUNNING (or STATE=QUEUED with QUEUE_POS if another VM is active; queued jobs drain FIFO automatically) and check stdout.log, then use zero-token schedule timers.",
            **meta,
        }

    if name == "colab_relay_submit_configs":
        proj = _resolve_project(r, args["project"])
        outbox = os.path.join(proj["dir"], "outbox")
        bname = args["name"]
        if os.path.exists(os.path.join(outbox, f"{bname}.batch")) or os.path.exists(
            os.path.join(proj["dir"], "inbox", bname, "STATUS")
        ):
            raise ValueError(f"Batch {proj['id']}/{bname} already exists; pick a fresh batch name.")
        md_arg = args["mount_drive"] if "mount_drive" in args and args["mount_drive"] is not None else None
        meta = make_batch.write_batch(
            name=bname,
            configs=args["configs"],
            per_task=args.get("per_task"),
            time=args.get("time", "01:00:00"),
            gpu=args.get("gpu", proj["default_gpu"] or "L4"),
            gpu_fallback=args.get("gpu_fallback"),
            tpu=args.get("tpu"),
            high_mem=bool(args.get("high_mem", False)),
            mount_drive=md_arg,
            keep_warm_sec=int(args.get("keep_warm_sec", 0)),
            pip_packages=args.get("pip_packages"),
            setup_commands=args.get("setup_commands"),
            outbox=outbox,
        )
        daemon_info = None
        if args.get("auto_start_daemon", True):
            daemon_info = r.start_daemon()
        r.wake_daemon()
        return {
            "submitted": True,
            "project": proj["id"],
            "batch": bname,
            "inbox_dir": os.path.join(proj["dir"], "inbox", bname),
            "daemon": daemon_info,
            **meta,
        }

    if name == "colab_relay_batch_status":
        bname = args["name"]
        proj = _resolve_project(r, args.get("project"), batch_name=bname)
        inbox = os.path.join(proj["dir"], "inbox", bname)
        status_kv = relay_mod.parse_kv_file(os.path.join(inbox, "STATUS"))
        if not status_kv and os.path.isfile(os.path.join(proj["dir"], "outbox", f"{bname}.batch")):
            status_kv = {"STATE": "QUEUED_IN_OUTBOX", "PROJECT": proj["id"], "BATCH": bname}
        elif not status_kv:
            raise FileNotFoundError(f"Batch {bname!r} not found in project {proj['id']!r}")

        art_dir = os.path.join(inbox, "artifacts")
        all_artifacts = []
        if os.path.isdir(art_dir):
            for dp, _, fns in os.walk(art_dir):
                for fn in sorted(fns):
                    all_artifacts.append(os.path.relpath(os.path.join(dp, fn), art_dir))
        all_artifacts.sort()
        max_art = max(1, min(500, int(args.get("max_artifacts", 50))))

        status_path = os.path.join(inbox, "STATUS")
        updated_at = status_kv.get("UPDATED")
        ref_ts = None
        if updated_at:
            try:
                ref_ts = datetime.datetime.strptime(updated_at, "%Y-%m-%dT%H:%M:%SZ").replace(
                    tzinfo=datetime.timezone.utc
                ).timestamp()
            except ValueError:
                ref_ts = None
        if ref_ts is None and os.path.isfile(status_path):
            ref_ts = os.path.getmtime(status_path)
            updated_at = relay_mod.iso_from_ts(ref_ts)
        age_hours = round(max(0.0, (time.time() - ref_ts) / 3600.0), 2) if ref_ts is not None else None
        is_terminal = status_kv.get("STATE") in ("DONE", "FAILED", "TIMEOUT", "CANCELLED")
        stale = bool(is_terminal and age_hours is not None and age_hours >= 24.0)

        res = {
            "project": proj["id"],
            "batch": bname,
            "inbox_dir": inbox,
            "status": status_kv,
            "updated_at": updated_at,
            "age_hours": age_hours,
            "stale": stale,
            "artifact_count": len(all_artifacts),
            "artifacts": all_artifacts[:max_art],
            "artifacts_truncated": len(all_artifacts) > max_art,
            "stdout_tail": _tail_file(os.path.join(inbox, "stdout.log"), int(args.get("tail_lines", 60))),
        }
        fail_p = os.path.join(inbox, "FAIL_SAMPLE.txt")
        if args.get("include_errors", True) and os.path.isfile(fail_p):
            res["fail_sample"] = _tail_file(fail_p, 120)
        return res

    if name == "colab_relay_retry_batch":
        retried = r.retry_batch(args["name"], project_id=args.get("project"))
        return {"retried_batches": retried}

    if name == "colab_relay_cancel":
        bname = args["name"]
        proj = _resolve_project(r, args.get("project"), batch_name=bname)
        cancel_p = os.path.join(proj["dir"], "outbox", f"{bname}.cancel")
        relay_mod.atomic_write(cancel_p, f"{relay_mod.now_iso()}\n")
        if not r.wake_daemon():
            r.run_cycle(force_refresh=True)
        return {"cancel_requested": True, "project": proj["id"], "batch": bname}

    if name == "colab_relay_stop_warm":
        stopped = r.stop_warm(project_id=args.get("project"))
        return {"stopped_warm_sessions": stopped}

    raise ValueError(f"Unknown tool: {name}")


def _read_message(stream):
    first = stream.readline()
    if not first:
        return None, None
    stripped = first.strip()
    if not stripped:
        return "skip", None
    if stripped.lower().startswith(b"content-length:"):
        length = int(stripped.split(b":", 1)[1].strip())
        while True:
            hdr = stream.readline()
            if not hdr or hdr in (b"\r\n", b"\n"):
                break
        body = stream.read(length)
        return "framed", json.loads(body.decode("utf-8"))
    return "line", json.loads(stripped.decode("utf-8"))


def _write_message(stream, framing, payload):
    raw = json.dumps(payload, separators=(",", ":")).encode("utf-8")
    if framing == "framed":
        stream.write(f"Content-Length: {len(raw)}\r\n\r\n".encode("ascii") + raw)
    else:
        stream.write(raw + b"\n")
    stream.flush()


def main():
    in_s = sys.stdin.buffer
    out_s = sys.stdout.buffer
    while True:
        try:
            framing, msg = _read_message(in_s)
        except Exception:
            break
        if framing is None:
            break
        if framing == "skip" or not isinstance(msg, dict):
            continue

        method = msg.get("method")
        msg_id = msg.get("id")
        params = msg.get("params") or {}

        if msg_id is None:
            continue

        if method == "initialize":
            proto = params.get("protocolVersion", "2024-11-05")
            resp = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "result": {
                    "protocolVersion": proto,
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "colab-relay", "version": "0.1.3"},
                },
            }
        elif method == "ping":
            resp = {"jsonrpc": "2.0", "id": msg_id, "result": {}}
        elif method == "tools/list":
            resp = {"jsonrpc": "2.0", "id": msg_id, "result": {"tools": TOOLS}}
        elif method == "tools/call":
            tname = params.get("name")
            targs = params.get("arguments") or {}
            try:
                out = _handle_tool(tname, targs)
                resp = {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": json.dumps(out, indent=2)}],
                        "isError": False,
                    },
                }
            except Exception as e:
                resp = {
                    "jsonrpc": "2.0",
                    "id": msg_id,
                    "result": {
                        "content": [{"type": "text", "text": f"Error: {e}\n{traceback.format_exc()}"}],
                        "isError": True,
                    },
                }
        else:
            resp = {
                "jsonrpc": "2.0",
                "id": msg_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }

        _write_message(out_s, framing, resp)


if __name__ == "__main__":
    main()
