"""colab-relay cost-balanced batch planner (drop-in compatible with eth-euler-relay/lib/pack.py)."""
import glob
import json
import math
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
IGNORE = ("seed",)


def _key(cfg, exact=True):
    kw = {k: v for k, v in cfg.get("kwargs", {}).items() if k not in IGNORE}
    return (cfg.get("module"), cfg.get("fn"), json.dumps(kw, sort_keys=True) if exact else "")


def history_cost(inbox=os.path.join(HERE, "inbox"), default=None):
    exact, by_fn = {}, {}
    for f in glob.glob(os.path.join(inbox, "*", "*.json")):
        if f.endswith(".err.json"):
            continue
        try:
            with open(f, encoding="utf-8") as fh:
                r = json.load(fh)
        except Exception:
            continue
        s, c = r.get("seconds"), r.get("config")
        if s is None or c is None:
            continue
        exact.setdefault(_key(c), []).append(s)
        by_fn.setdefault(_key(c, exact=False), []).append(s)

    def cost(cfg):
        for table, k in ((exact, _key(cfg)), (by_fn, _key(cfg, exact=False))):
            if k in table:
                return statistics.median(table[k])
        return default

    return cost


def _fmt(sec):
    sec = int(math.ceil(sec))
    return f"{sec // 3600:02d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


def plan(configs, cost, target_task_min=30, per_task=None, safety=1.4, min_time_min=10, max_time="12:00:00"):
    c = [cost(x) for x in configs]
    if any(v is None for v in c):
        unknown = sum(v is None for v in c)
        raise ValueError(
            f"{unknown} configs have no cost estimate: run a pilot batch first or pass cost=lambda cfg: <seconds>"
        )
    n = len(configs)
    if per_task is None:
        per_task = max(1, min(n, int(target_task_min * 60 / max(statistics.mean(c), 1e-3))))
    tasks = -(-n // per_task)
    cap = [per_task] * (tasks - 1) + [n - (tasks - 1) * per_task]
    bins, load = [[] for _ in range(tasks)], [0.0] * tasks
    for i in sorted(range(n), key=lambda i: -c[i]):
        t = min((j for j in range(tasks) if len(bins[j]) < cap[j]), key=lambda j: load[j])
        bins[t].append(i)
        load[t] += c[i]
    out = [configs[i] for b in bins for i in b]
    loads = [sum(c[i] for i in b) for b in bins]
    h, m, s = map(int, max_time.split(":"))
    tsec = max(min_time_min * 60, safety * max(loads) + 180)
    if tsec > h * 3600 + m * 60 + s:
        raise ValueError(f"heaviest task needs {_fmt(tsec)} > {max_time}: lower per_task or split the batch")
    report = (
        f"{n} configs -> {tasks} tasks x {per_task}; predicted total {sum(c) / 3600:.2f} VM-h; "
        f"task load min/median/max {min(loads) / 60:.1f}/{statistics.median(loads) / 60:.1f}/"
        f"{max(loads) / 60:.1f} min; TIME={_fmt(tsec)}"
    )
    return dict(configs=out, per_task=per_task, time=_fmt(tsec), tasks=tasks, report=report)
