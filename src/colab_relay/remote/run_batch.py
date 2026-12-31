"""colab-relay, remote VM side: run config slice [t*PER_TASK, (t+1)*PER_TASK).

Identical result JSON schema to eth-euler-relay/remote/run_batch.py so downstream
analysis scripts (extract_curves.py, pack.history_cost) read both transparently.
"""
import importlib.util
import json
import os
import socket
import sys
import time
import traceback


def _default(o):
    try:
        import numpy as np
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, np.generic):
            return o.item()
    except Exception:
        pass
    return str(o)


def _load(path, cache={}):
    if path not in cache:
        spec = importlib.util.spec_from_file_location(f"m{len(cache)}", path)
        mod = importlib.util.module_from_spec(spec)
        mod_dir = os.path.dirname(path)
        if mod_dir not in sys.path:
            sys.path.insert(0, mod_dir)
        spec.loader.exec_module(mod)
        cache[path] = mod
    return cache[path]


def _write(path, rec):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(rec, f, default=_default)
    os.replace(tmp, path)


def main():
    batch_file, task, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
    per = int(os.environ.get("PER_TASK", "1"))
    deadline = float(os.environ.get("DEADLINE", "0"))
    repo = os.environ["REPO"]
    if repo not in sys.path:
        sys.path.insert(0, repo)
    with open(batch_file, encoding="utf-8") as fh:
        cfgs = json.load(fh)["configs"]
    os.makedirs(out, exist_ok=True)
    t_start, longest = time.time(), 0.0
    lo, hi = task * per, min((task + 1) * per, len(cfgs))
    any_err = False
    for i in range(lo, hi):
        c = cfgs[i]
        cid = c.get("id", f"cfg_{i:06d}")
        path = os.path.join(out, cid + ".json")
        if os.path.exists(path):
            continue
        if deadline and (time.time() - t_start) + longest > deadline:
            print(f"[colab-relay] deadline reached; left configs {i}..{hi - 1} for resubmission", flush=True)
            break
        t0 = time.time()
        rec = {"id": cid, "index": i, "config": c, "host": socket.gethostname(), "backend": "colab"}
        try:
            mod = _load(os.path.join(repo, c["module"]))
            rec["result"] = getattr(mod, c["fn"])(**c.get("kwargs", {}))
            rec["status"] = "ok"
            rec["seconds"] = time.time() - t0
            _write(path, rec)
        except Exception:
            any_err = True
            rec["status"] = "error"
            rec["error"] = traceback.format_exc()
            rec["seconds"] = time.time() - t0
            _write(os.path.join(out, cid + ".err.json"), rec)
            print(rec["error"], flush=True)
        longest = max(longest, time.time() - t0)
        print(f"{cid}: {rec['status']} in {time.time() - t0:.1f}s", flush=True)
    sys.exit(1 if any_err else 0)


if __name__ == "__main__":
    main()
