"""colab-relay agent-side helper: write outbox/<name>.json + outbox/<name>.batch.

Drop-in compatible with eth-euler-relay's write_batch() for config-array sweeps, plus
write_script_batch() for standalone GPU/TPU training commands.
Nothing here executes on the Mac; outbox files are parsed as data by ~/colab-relay/relay.py.
"""
import json
import os
import re

OUTBOX = os.path.join(os.path.dirname(os.path.abspath(__file__)), "outbox")

CU_RATES = {
    ("CPU", False): 0.10,
    ("CPU", True): 0.25,
    ("T4", False): 1.50,
    ("T4", True): 2.00,
    ("L4", False): 3.00,  # observed ~2.73 CU/hr
    ("L4", True): 3.00,
    ("G4", False): 12.00,
    ("G4", True): 12.00,
    ("A100", False): 15.00,
    ("A100", True): 18.00,
    ("H100", False): 30.00,
    ("H100", True): 30.00,
    ("V5E1", False): 10.00,
    ("V5E1", True): 10.00,
    ("V6E1", False): 12.00,
    ("V6E1", True): 12.00,
    ("DEFAULT", False): 3.00,
    ("DEFAULT", True): 3.00,
}

VALID_GPUS = {"CPU", "NONE", "0", "1", "DEFAULT", "T4", "L4", "G4", "A100", "H100"}
VALID_TPUS = {"V5E1", "V6E1"}
VALID_ALL_ACCELS = {"CPU", "T4", "L4", "G4", "A100", "H100", "V5E1", "V6E1"}


def _atomic_write(path, text):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
    os.replace(tmp, path)


def _normalize_hw(gpu, tpu):
    if tpu is not None and str(tpu).strip():
        tpu_norm = str(tpu).strip().upper()
        assert tpu_norm in VALID_TPUS, f"Unsupported TPU {tpu!r}; choose from {sorted(VALID_TPUS)}"
        return "CPU", tpu_norm, tpu_norm
    if isinstance(gpu, bool):
        gpu_norm = "DEFAULT" if gpu else "CPU"
    elif gpu is None:
        gpu_norm = "CPU"
    else:
        g = str(gpu).strip().upper()
        assert g in VALID_GPUS, f"Unsupported GPU {gpu!r}; choose from {sorted(VALID_GPUS)}"
        if g in ("0", "NONE"):
            gpu_norm = "CPU"
        elif g == "1":
            gpu_norm = "DEFAULT"
        else:
            gpu_norm = g
    return gpu_norm, "", gpu_norm


def normalize_fallback_list(gpu_fallback):
    """Validate and normalize fallback specs like ['T4'] (same/lower tier by default)."""
    if not gpu_fallback:
        return []
    if isinstance(gpu_fallback, str):
        raw_items = [x.strip() for x in gpu_fallback.split(",") if x.strip()]
    elif isinstance(gpu_fallback, (list, tuple)):
        raw_items = [str(x).strip() for x in gpu_fallback if str(x).strip()]
    else:
        raise AssertionError("gpu_fallback must be a list[str] or comma-separated str")

    normalized = []
    for item in raw_items:
        parts = item.split(":", 1)
        acc = parts[0].strip().upper()
        if acc in ("0", "NONE"):
            acc = "CPU"
        assert acc in VALID_ALL_ACCELS, f"Unsupported fallback accelerator {acc!r}; choose from {sorted(VALID_ALL_ACCELS)}"
        if len(parts) == 2:
            mod = parts[1].strip().lower()
            assert mod in ("high_mem", "hm", "standard", "std"), (
                f"Invalid shape modifier {mod!r} in {item!r} (expected :high_mem or :standard)"
            )
            suffix = ":high_mem" if mod in ("high_mem", "hm") else ":standard"
            tok = f"{acc}{suffix}"
        else:
            tok = acc
        if tok not in normalized:
            normalized.append(tok)
    return normalized


def _parse_hours(time_str):
    assert re.fullmatch(r"\d{1,3}:[0-5]\d:[0-5]\d", time_str), f"Invalid TIME {time_str!r} (expected HH:MM:SS)"
    h, m, s = map(int, time_str.split(":"))
    hrs = h + m / 60.0 + s / 3600.0
    assert hrs > 0, "TIME must be > 00:00:00"
    return hrs


def estimate_cu_rate(accel, high_mem=False):
    return CU_RATES.get((accel.upper(), bool(high_mem)), 15.0)


def write_batch(
    name,
    configs,
    per_task=None,
    time="01:00:00",
    throttle=2,
    mem_gb=4,
    est_core_hours=None,
    note="",
    gpu="L4",
    cpus=None,
    tpu=None,
    high_mem=False,
    gpu_fallback=None,
    mount_drive=None,
    keep_warm_sec=0,
    pip_packages=None,
    setup_commands=None,
    outbox=None,
):
    """Write a config-array batch (`configs` = list of {id, module, fn, kwargs})."""
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name), f"Invalid batch name {name!r}"
    assert isinstance(configs, list) and len(configs) >= 1, "configs must be a non-empty list"
    hrs = _parse_hours(time)
    ids = [c["id"] for c in configs]
    assert len(set(ids)) == len(ids), "config ids must be unique"
    if per_task is None:
        per_task = len(configs)
    assert isinstance(per_task, int) and per_task >= 1, "per_task must be int >= 1"
    assert isinstance(throttle, int) and throttle >= 1, "throttle must be int >= 1"
    assert isinstance(keep_warm_sec, int) and keep_warm_sec >= 0, "keep_warm_sec must be int >= 0"

    gpu_norm, tpu_norm, accel = _normalize_hw(gpu, tpu)
    fb_list = normalize_fallback_list(gpu_fallback)
    target_outbox = outbox or OUTBOX
    os.makedirs(target_outbox, exist_ok=True)

    payload = {
        "name": name,
        "mode": "configs",
        "note": note,
        "configs": configs,
        "gpu_fallback": fb_list,
        "mount_drive": None if mount_drive is None else bool(mount_drive),
        "pip_packages": list(pip_packages or []),
        "setup_commands": list(setup_commands or []),
    }
    _atomic_write(os.path.join(target_outbox, f"{name}.json"), json.dumps(payload, indent=1))

    tasks = -(-len(configs) // per_task)
    rate = estimate_cu_rate(accel, high_mem=high_mem)
    bound_cu = tasks * hrs * rate
    lines = [
        "MODE=configs",
        f"N_CONFIGS={len(configs)}",
        f"PER_TASK={per_task}",
        f"TIME={time}",
        f"THROTTLE={throttle}",
        f"MEM_GB={int(mem_gb)}",
        f"GPU={gpu_norm}",
        f"HIGH_MEM={1 if high_mem else 0}",
        f"KEEP_WARM_SEC={keep_warm_sec}",
    ]
    if mount_drive is not None:
        lines.append(f"MOUNT_DRIVE={1 if mount_drive else 0}")
    if fb_list:
        lines.append(f"GPU_FALLBACK={','.join(fb_list)}")
    if tpu_norm:
        lines.append(f"TPU={tpu_norm}")
    if cpus is not None:
        lines.append(f"CPUS={int(cpus)}")
    lines.append("# informational only (relay computes its own cap bounds):")
    lines.append(f"EST_CORE_HOURS={est_core_hours}")
    lines.append(f"BOUND_CU={bound_cu:.2f}")
    _atomic_write(os.path.join(target_outbox, f"{name}.batch"), "\n".join(lines) + "\n")
    return {"tasks": tasks, "accelerator": accel, "gpu_fallback": fb_list, "bound_cu": round(bound_cu, 3)}


def write_script_batch(
    name,
    command,
    time="02:00:00",
    gpu="L4",
    tpu=None,
    high_mem=False,
    gpu_fallback=None,
    env=None,
    mount_drive=None,
    keep_warm_sec=0,
    pull_globs=None,
    pip_packages=None,
    setup_commands=None,
    workdir=None,
    note="",
    outbox=None,
):
    """Write a standalone command/script batch (e.g. PyTorch/JAX training script)."""
    assert re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name), f"Invalid batch name {name!r}"
    assert isinstance(command, (str, list)) and command, "command must be a non-empty str or list[str]"
    if isinstance(command, list):
        assert all(isinstance(x, str) for x in command), "command list elements must be strings"
    hrs = _parse_hours(time)
    assert isinstance(keep_warm_sec, int) and keep_warm_sec >= 0, "keep_warm_sec must be int >= 0"
    if env is not None:
        assert isinstance(env, dict), "env must be a dict[str, str]"
        for k, v in env.items():
            assert re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", str(k)), f"Invalid env var name {k!r}"

    gpu_norm, tpu_norm, accel = _normalize_hw(gpu, tpu)
    fb_list = normalize_fallback_list(gpu_fallback)
    target_outbox = outbox or OUTBOX
    os.makedirs(target_outbox, exist_ok=True)

    payload = {
        "name": name,
        "mode": "script",
        "note": note,
        "command": command,
        "gpu_fallback": fb_list,
        "mount_drive": None if mount_drive is None else bool(mount_drive),
        "env": {str(k): str(v) for k, v in (env or {}).items()},
        "pull_globs": list(pull_globs or []),
        "pip_packages": list(pip_packages or []),
        "setup_commands": list(setup_commands or []),
        "workdir": workdir or "",
    }
    _atomic_write(os.path.join(target_outbox, f"{name}.json"), json.dumps(payload, indent=1))

    rate = estimate_cu_rate(accel, high_mem=high_mem)
    bound_cu = hrs * rate
    lines = [
        "MODE=script",
        "N_CONFIGS=1",
        "PER_TASK=1",
        f"TIME={time}",
        "THROTTLE=1",
        f"GPU={gpu_norm}",
        f"HIGH_MEM={1 if high_mem else 0}",
        f"KEEP_WARM_SEC={keep_warm_sec}",
    ]
    if mount_drive is not None:
        lines.append(f"MOUNT_DRIVE={1 if mount_drive else 0}")
    if fb_list:
        lines.append(f"GPU_FALLBACK={','.join(fb_list)}")
    if tpu_norm:
        lines.append(f"TPU={tpu_norm}")
    lines.append(f"# informational only:\nBOUND_CU={bound_cu:.2f}")
    _atomic_write(os.path.join(target_outbox, f"{name}.batch"), "\n".join(lines) + "\n")
    return {"tasks": 1, "accelerator": accel, "gpu_fallback": fb_list, "bound_cu": round(bound_cu, 3)}
