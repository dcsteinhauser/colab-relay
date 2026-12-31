"""colab-relay, detached remote VM supervisor.

Runs inside a detached process group (`start_new_session=True`) on the Colab VM:
1. Loads job_spec.json into memory and scrubs `env` secrets from disk immediately.
2. Checks cached setup hash; runs project setup script, pip_packages, and setup_commands if changed.
3. Executes either `run_batch.py` (mode == 'configs') or user `command` (mode == 'script').
4. Atomically writes `<job_dir>/done.json` with exit_code and elapsed_s.
"""
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback


def _atomic_json(path, obj, mode=None):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f)
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def _run_checked(cmd, cwd, env, shell=False):
    print(f"[colab-relay] + {cmd if isinstance(cmd, str) else ' '.join(cmd)}", flush=True)
    proc = subprocess.run(cmd, cwd=cwd, env=env, shell=shell)
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {proc.returncode}: {cmd}")


def _ensure_setup(spec, repo_dir, cache_dir, env):
    os.makedirs(cache_dir, exist_ok=True)
    setup_rel = spec.get("setup_script") or ""
    setup_path = os.path.join(repo_dir, setup_rel) if setup_rel else ""
    setup_body = ""
    if setup_rel and os.path.isfile(setup_path):
        with open(setup_path, "r", encoding="utf-8", errors="replace") as f:
            setup_body = f.read()

    pip_pkgs = spec.get("pip_packages") or []
    setup_cmds = spec.get("setup_commands") or []
    if not setup_body and not pip_pkgs and not setup_cmds:
        return

    h = hashlib.sha256()
    h.update(setup_body.encode("utf-8"))
    h.update(json.dumps(pip_pkgs, sort_keys=True).encode("utf-8"))
    h.update(json.dumps(setup_cmds, sort_keys=True).encode("utf-8"))
    for dep_file in ("pyproject.toml", "requirements.txt"):
        p = os.path.join(repo_dir, dep_file)
        if os.path.isfile(p):
            with open(p, "rb") as fh:
                h.update(fh.read())
    digest = h.hexdigest()

    marker = os.path.join(cache_dir, f"{spec['project_id']}.setup_hash")
    if os.path.isfile(marker):
        with open(marker, "r", encoding="utf-8") as f:
            if f.read().strip() == digest:
                print(f"[colab-relay] Setup cache hit ({digest[:10]}), skipping setup.", flush=True)
                return

    print(f"[colab-relay] Running environment setup ({digest[:10]})...", flush=True)
    if setup_rel and os.path.isfile(setup_path):
        _run_checked(["bash", setup_path], cwd=repo_dir, env=env)
    if pip_pkgs:
        try:
            _run_checked(["uv", "pip", "install", "--system"] + list(pip_pkgs), cwd=repo_dir, env=env)
        except Exception:
            _run_checked([sys.executable, "-m", "pip", "install"] + list(pip_pkgs), cwd=repo_dir, env=env)
    for cmd in setup_cmds:
        _run_checked(["bash", "-lc", cmd], cwd=repo_dir, env=env)

    with open(marker, "w", encoding="utf-8") as f:
        f.write(digest)
    print("[colab-relay] Environment setup complete.", flush=True)


def main():
    job_dir = sys.argv[1]
    t0 = time.time()
    spec_path = os.path.join(job_dir, "job_spec.json")
    with open(spec_path, "r", encoding="utf-8") as f:
        spec = json.load(f)

    spec_env = dict(spec.get("env") or {})
    # Scrub injected secret values from job_spec.json on disk immediately after reading into memory.
    if spec_env:
        scrubbed = dict(spec)
        scrubbed["env"] = {k: "<REDACTED>" for k in spec_env}
        try:
            _atomic_json(spec_path, scrubbed, mode=0o600)
        except Exception:
            pass

    croot = os.environ.get("COLAB_VM_CONTENT_ROOT", "/content")
    repo_dir = spec.get("repo_dir") or os.path.join(croot, spec["repo_subpath"])
    cache_dir = spec.get("cache_dir") or os.path.join(croot, spec["cache_subpath"])
    results_dir = os.path.join(job_dir, "results")
    os.makedirs(results_dir, exist_ok=True)
    os.makedirs(repo_dir, exist_ok=True)

    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    for k, v in spec_env.items():
        env[str(k)] = str(v)
    if env.get("HF_TOKEN") and not env.get("HUGGING_FACE_HUB_TOKEN"):
        env["HUGGING_FACE_HUB_TOKEN"] = env["HF_TOKEN"]
    elif env.get("HUGGING_FACE_HUB_TOKEN") and not env.get("HF_TOKEN"):
        env["HF_TOKEN"] = env["HUGGING_FACE_HUB_TOKEN"]

    exit_code = 1
    err_msg = ""
    try:
        _ensure_setup(spec, repo_dir, cache_dir, env)
        mode = spec.get("mode", "configs")
        if mode == "configs":
            env["REPO"] = repo_dir
            env["PER_TASK"] = str(spec.get("per_task", 1))
            env["DEADLINE"] = str(spec.get("deadline_sec", 0))
            cmd = [
                sys.executable,
                os.path.join(job_dir, "run_batch.py"),
                os.path.join(job_dir, "batch.json"),
                str(spec.get("task_id", 0)),
                results_dir,
            ]
            proc = subprocess.run(cmd, cwd=repo_dir, env=env)
            exit_code = proc.returncode
        elif mode == "script":
            workdir = os.path.join(repo_dir, spec["workdir"]) if spec.get("workdir") else repo_dir
            command = spec["command"]
            if isinstance(command, str):
                proc = subprocess.run(["bash", "-lc", command], cwd=workdir, env=env)
            else:
                proc = subprocess.run(list(command), cwd=workdir, env=env)
            exit_code = proc.returncode
        else:
            raise ValueError(f"Unknown job mode: {mode!r}")
    except Exception:
        err_msg = traceback.format_exc()
        print(err_msg, flush=True)
        exit_code = 1

    _atomic_json(
        os.path.join(job_dir, "done.json"),
        {
            "exit_code": int(exit_code),
            "ended_ts": time.time(),
            "elapsed_s": round(time.time() - t0, 2),
            "error": err_msg,
        },
    )
    print(f"[colab-relay] Worker finished with exit_code={exit_code} in {time.time() - t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
