#!/usr/bin/env python3
"""colab-relay: Headless Google Colab compute relay with CU caps, GPU fallback, warm-pool TTL, and orphan reaper.

Trust boundary: lives in ~/colab-relay/ outside agent workspaces. Parses project outbox/ files
strictly as data; nothing written by an agent in outbox/ ever executes on the Mac.
"""
import argparse
import datetime
import fcntl
import fnmatch
import glob
import io
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tarfile
import tempfile
import time
import traceback

PACKAGE_DIR = os.path.dirname(os.path.abspath(__file__))
RELAY_HOME = os.path.abspath(os.environ.get("COLAB_RELAY_HOME", os.path.expanduser("~/colab-relay")))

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
}

VALID_ALL_ACCELS = {"CPU", "T4", "L4", "G4", "A100", "H100", "V5E1", "V6E1"}

DEFAULT_EXCLUDES = [
    ".git",
    ".git/*",
    ".env",
    ".env.*",
    ".eth_euler",
    ".eth_euler/*",
    ".colab_relay",
    ".colab_relay/*",
    "__pycache__",
    "*.pyc",
    ".venv",
    "venv",
    "node_modules",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "local_results",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.safetensors",
    "wandb",
]

SESSION_LINE_RE = re.compile(
    r"^\[(?P<name>[^\]]+)\]\s+(?P<endpoint>\S+)\s+\|\s+Hardware:\s+(?P<hw>[^|]+?)\s+\|"
)
NAME_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
TIME_RE = re.compile(r"^\d{1,3}:[0-5]\d:[0-5]\d$")
ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


class AllocationFailure(Exception):
    def __init__(self, kind, detail):
        super().__init__(detail)
        self.kind = kind
        self.detail = detail


def now_iso():
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_from_ts(ts):
    if not ts:
        return None
    try:
        return datetime.datetime.fromtimestamp(float(ts), tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except (ValueError, TypeError, OSError):
        return None


def colab_bin():
    env_bin = os.environ.get("COLAB_BIN")
    if env_bin:
        return env_bin
    found = shutil.which("colab")
    if found:
        return found
    return os.path.expanduser("~/.local/bin/colab")


def colab_tool_python():
    """Locate google-colab-cli's virtualenv Python dynamically without hardcoded paths.

    Returns None when COLAB_BIN is overridden (preserving mock-CLI test harnesses).
    """
    if os.environ.get("COLAB_BIN"):
        return None
    cbin = colab_bin()
    if os.path.isfile(cbin):
        try:
            with open(cbin, "rb") as f:
                first_line = f.readline(512).decode("utf-8", errors="ignore").strip()
            if first_line.startswith("#!"):
                parts = first_line[2:].strip().split()
                if parts:
                    interp = parts[0]
                    if (
                        os.path.isfile(interp)
                        and os.access(interp, os.X_OK)
                        and "python" in os.path.basename(interp).lower()
                        and not interp.endswith("/env")
                    ):
                        return interp
        except OSError:
            pass
    uv_fallback = os.path.expanduser("~/.local/share/uv/tools/google-colab-cli/bin/python")
    if os.path.isfile(uv_fallback) and os.access(uv_fallback, os.X_OK):
        return uv_fallback
    return None


def atomic_write(path, content, mode=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(content)
    if mode is not None:
        os.chmod(tmp, mode)
    os.replace(tmp, path)


def atomic_write_json(path, obj):
    atomic_write(path, json.dumps(obj, indent=2, sort_keys=True) + "\n")


def read_json(path, default):
    if not os.path.isfile(path):
        return default
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return default


def parse_hms(s):
    if not TIME_RE.fullmatch(s or ""):
        raise ValueError(f"Invalid HH:MM:SS time {s!r}")
    h, m, sec = map(int, s.split(":"))
    total = h * 3600 + m * 60 + sec
    if total <= 0:
        raise ValueError("TIME must be > 0")
    return total


def parse_kv_file(path):
    out = {}
    if not os.path.isfile(path):
        return out
    with open(path, "r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def _redact_snippet(text, limit=400):
    if text is None:
        return ""
    if isinstance(text, bytes):
        text = text.decode("utf-8", errors="replace")
    s = re.sub(r"ya29\.[A-Za-z0-9._-]+", "REDACTED", str(text))
    s = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}", r"\1REDACTED", s)
    s = re.sub(r"(?i)(colab-runtime-proxy-token=)[^&\s\"']+", r"\1REDACTED", s)
    return " ".join(s.split())[:limit]


def cu_rate_for(accel, high_mem=False):
    return CU_RATES.get((accel.upper(), bool(high_mem)), 15.0)


def hw_kind_for(accel):
    a = accel.upper()
    if a in ("V5E1", "V6E1"):
        return "TPU"
    if a == "CPU":
        return "CPU"
    return "GPU"


def parse_accel_candidate(token, default_gpu="L4", default_high_mem=False):
    """Parse 'L4', 'G4', 'A100:high_mem', 'T4:standard' -> (accel, hw_kind, high_mem)."""
    parts = token.strip().split(":", 1)
    acc = parts[0].strip().upper()
    if acc in ("0", "NONE", ""):
        acc = "CPU"
    elif acc in ("1", "DEFAULT"):
        acc = default_gpu.upper()
    if acc not in VALID_ALL_ACCELS:
        raise ValueError(f"Unsupported accelerator {acc!r} in {token!r}")
    if len(parts) == 2:
        mod = parts[1].strip().lower()
        if mod in ("high_mem", "hm"):
            hm = True
        elif mod in ("standard", "std"):
            hm = False
        else:
            raise ValueError(f"Unsupported shape modifier {mod!r} in {token!r}")
    else:
        hm = bool(default_high_mem)
    return acc, hw_kind_for(acc), hm


def classify_assign_error(text, timed_out=False):
    """Classify allocation failure output into RATE_LIMITED, HTTP_412, HTTP_400, HTTP_503, or OTHER."""
    t = " ".join((text or "").split())
    low = t.lower()
    if '"outcome": 5' in low or '"outcome":5' in low or "abusive activity" in low:
        return "RATE_LIMITED", "HTTP 503 outcome=5 (Colab automated retry rate/abuse restriction)"
    if (
        "too_many_active_runtimes" in low
        or "precondition failed" in low
        or "too many active sessions" in low
        or "http 412" in low
        or " 412 " in low
    ):
        return "HTTP_412", "HTTP 412 session/concurrency limit"
    if "not_eligible" in low or "rejected accelerator" in low or "http 400" in low:
        return "HTTP_400", f"HTTP 400 accelerator rejected ({t[:140]})"
    if "no_runtimes" in low:
        suffix = " (context deadline exceeded)" if "deadline exceeded" in low else ""
        return "HTTP_503", f"NO_RUNTIMES capacity unavailable{suffix}"
    if "resource_exhausted" in low:
        return "HTTP_503", f"RESOURCE_EXHAUSTED ({t[:140]})"
    if "error 503 (service unavailable)!!1" in low:
        return "HTTP_503", "HTTP 503 (30s edge timeout / capacity unavailable)"
    if (
        timed_out
        or "timed_out" in low
        or "http 503" in low
        or "503 service unavailable" in low
        or "temporarily unavailable" in low
        or ("allocation request" in low and "timed out" in low)
        or "http 502" in low
        or "http 504" in low
    ):
        return "HTTP_503", "HTTP 503 capacity unavailable"
    return "OTHER", t[:200] or "unknown colab new error"


class Relay:
    def __init__(self, home=RELAY_HOME):
        self.home = os.path.abspath(home)
        self.state_dir = os.path.join(self.home, "state")
        self.projects_dir = os.path.join(self.home, "projects")
        self.lib_dir = os.path.join(self.home, "lib") if os.path.isdir(os.path.join(self.home, "lib")) else os.path.join(PACKAGE_DIR, "lib")
        self.remote_dir = os.path.join(self.home, "remote") if os.path.isdir(os.path.join(self.home, "remote")) else os.path.join(PACKAGE_DIR, "remote")
        self.secrets_path = os.path.join(self.home, "secrets.env")
        self.sessions_cfg = os.path.join(self.state_dir, "sessions.json")
        self.runtime_ids_path = os.path.join(self.state_dir, "runtime_ids.json")
        self.runtime_state_path = os.path.join(self.state_dir, "runtime_state.json")
        self.warm_pool_path = os.path.join(self.state_dir, "warm_pool.json")
        self.api_cache_path = os.path.join(self.state_dir, "api_cache.json")
        self.ledger_path = os.path.join(self.state_dir, "cu_ledger.tsv")
        self.log_path = os.path.join(self.state_dir, "relay.log")
        self.events_path = os.path.join(self.state_dir, "events.log")
        self.load_path = os.path.join(self.state_dir, "LOAD")
        self.heartbeat_path = os.path.join(self.state_dir, "heartbeat")
        self.pid_path = os.path.join(self.state_dir, "relay.pid")
        self.lock_path = os.path.join(self.state_dir, "cycle.lock")
        self.ensure_initialized()

    def ensure_initialized(self):
        os.makedirs(self.state_dir, exist_ok=True)
        os.makedirs(self.projects_dir, exist_ok=True)
        caps_path = os.path.join(self.home, "caps")
        caps_ex = os.path.join(self.home, "caps.example")
        if not os.path.isfile(caps_ex):
            caps_ex = os.path.join(PACKAGE_DIR, "templates", "caps.example")
        if not os.path.isfile(caps_path) and os.path.isfile(caps_ex):
            with open(caps_ex, "r", encoding="utf-8") as f:
                atomic_write(caps_path, f.read(), mode=0o600)
        sec_ex_src = os.path.join(PACKAGE_DIR, "templates", "secrets.env.example")
        sec_ex_dst = os.path.join(self.home, "secrets.env.example")
        if os.path.isfile(sec_ex_src) and not os.path.isfile(sec_ex_dst):
            try:
                shutil.copy2(sec_ex_src, sec_ex_dst)
            except OSError:
                pass
        default_ws = os.path.join(self.home, "jobs")
        os.makedirs(default_ws, exist_ok=True)
        default_link = os.path.join(self.projects_dir, "default")
        if not os.path.lexists(default_link):
            self.link_project(default_ws, project_id="default", rel_dir=".colab_relay", default_gpu="L4", mount_drive=False)
        self.refresh_linked_project_helpers()

    def refresh_linked_project_helpers(self):
        """Keep make_batch.py and pack.py in linked project .colab_relay/ dirs in sync with lib/."""
        for proj in self.list_projects():
            if not os.path.isdir(proj["dir"]):
                continue
            for helper in ("make_batch.py", "pack.py"):
                src = os.path.join(self.lib_dir, helper)
                dst = os.path.join(proj["dir"], helper)
                if os.path.isfile(src):
                    try:
                        if not os.path.isfile(dst) or os.path.getmtime(src) > os.path.getmtime(dst):
                            shutil.copy2(src, dst)
                    except OSError:
                        pass

    def log(self, msg, project_dir=None):
        line = f"[{now_iso()}] {msg}\n"
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(line)
        if project_dir:
            p_log = os.path.join(project_dir, "state", "relay.log")
            os.makedirs(os.path.dirname(p_log), exist_ok=True)
            with open(p_log, "a", encoding="utf-8") as f:
                f.write(line)

    def append_event(self, project_id, project_dir, batch_name, final_state, ok_cnt, total_cnt, used_cu):
        line = f"{now_iso()}\t{project_id}\t{batch_name}\t{final_state}\tok={ok_cnt}/{total_cnt}\tused_cu={used_cu:.3f}\n"
        with open(self.events_path, "a", encoding="utf-8") as f:
            f.write(line)
        if project_dir:
            p_ev = os.path.join(project_dir, "state", "events.log")
            os.makedirs(os.path.dirname(p_ev), exist_ok=True)
            with open(p_ev, "a", encoding="utf-8") as f:
                f.write(line)

    def load_caps(self):
        raw = parse_kv_file(os.path.join(self.home, "caps"))
        allowed = {
            x.strip().upper()
            for x in raw.get("ALLOWED_ACCELERATORS", "CPU,T4,L4,G4,A100,V5E1,V6E1").split(",")
            if x.strip()
        }
        whitelist = {
            x.strip()
            for x in raw.get("SECRETS_ENV_WHITELIST", "HF_TOKEN,HUGGING_FACE_HUB_TOKEN,WANDB_API_KEY").split(",")
            if x.strip() and ENV_KEY_RE.fullmatch(x.strip())
        }
        return {
            "MIN_ACCOUNT_CU_RESERVE": float(raw.get("MIN_ACCOUNT_CU_RESERVE", "150")),
            "MAX_BATCH_CU": float(raw.get("MAX_BATCH_CU", "80")),
            "MAX_DAY_CU": float(raw.get("MAX_DAY_CU", "150")),
            "MAX_ROLLING_30D_CU": float(raw.get("MAX_ROLLING_30D_CU", "800")),
            "MAX_CONCURRENT_VMS": int(raw.get("MAX_CONCURRENT_VMS", "1")),
            "MAX_TIME": raw.get("MAX_TIME", "12:00:00"),
            "MAX_TIME_SEC": parse_hms(raw.get("MAX_TIME", "12:00:00")),
            "ALLOWED_ACCELERATORS": allowed,
            "ALLOW_HIGHER_TIER_FALLBACK": raw.get("ALLOW_HIGHER_TIER_FALLBACK", "0").strip().lower()
            in ("1", "true", "yes", "on"),
            "DEFAULT_GPU": raw.get("DEFAULT_GPU", "L4").upper(),
            "DEFAULT_IDLE_TTL_SEC": int(raw.get("DEFAULT_IDLE_TTL_SEC", "0")),
            "MAX_IDLE_TTL_SEC": int(raw.get("MAX_IDLE_TTL_SEC", "900")),
            "POLL_SEC": int(raw.get("POLL_SEC", "30")),
            "IDLE_API_REFRESH_SEC": int(raw.get("IDLE_API_REFRESH_SEC", "300")),
            "MAX_LAUNCH_ATTEMPTS": int(raw.get("MAX_LAUNCH_ATTEMPTS", "12")),
            "SECRETS_ENV_WHITELIST": whitelist,
            "MAX_ARTIFACT_MB": float(raw.get("MAX_ARTIFACT_MB", "250")),
            "ARTIFACT_SYNC_INTERVAL_SEC": int(raw.get("ARTIFACT_SYNC_INTERVAL_SEC", "900")),
            "AUTH_MODE": raw.get("AUTH_MODE", "oauth2"),
            "PUBLIC_API_PROJECT": raw.get("PUBLIC_API_PROJECT", "").strip(),
        }

    def load_secrets(self, caps=None):
        """Load whitelisted KEY=VALUE secrets from ~/colab-relay/secrets.env (never logged)."""
        caps = caps or self.load_caps()
        whitelist = caps["SECRETS_ENV_WHITELIST"]
        if not os.path.isfile(self.secrets_path):
            return {}
        try:
            st_mode = os.stat(self.secrets_path).st_mode & 0o777
            if st_mode & 0o077:
                os.chmod(self.secrets_path, 0o600)
        except OSError:
            pass
        secrets = {}
        with open(self.secrets_path, "r", encoding="utf-8", errors="replace") as f:
            for raw in f:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                k, v = line.split("=", 1)
                k = k.strip()
                v = v.strip()
                if len(v) >= 2 and ((v[0] == '"' and v[-1] == '"') or (v[0] == "'" and v[-1] == "'")):
                    v = v[1:-1].strip()
                if k in whitelist and v and v != "hf_replace_me":
                    secrets[k] = v
        return secrets

    def list_projects(self):
        projects = []
        if not os.path.isdir(self.projects_dir):
            return projects
        for entry in sorted(os.listdir(self.projects_dir)):
            if entry.endswith(".conf") or entry.startswith("."):
                continue
            link = os.path.join(self.projects_dir, entry)
            if not os.path.isdir(link):
                continue
            root = os.path.realpath(link)
            conf = parse_kv_file(os.path.join(self.projects_dir, f"{entry}.conf"))
            rel_dir = conf.get("DIR", ".colab_relay")
            relay_dir = os.path.join(root, rel_dir)
            projects.append(
                {
                    "id": entry,
                    "root": root,
                    "dir": relay_dir,
                    "rel_dir": rel_dir,
                    "default_gpu": conf.get("DEFAULT_GPU", ""),
                    "mount_drive": conf.get("MOUNT_DRIVE", "0") == "1",
                    "setup_script": conf.get("SETUP", ""),
                }
            )
        return projects

    def link_project(
        self,
        project_path,
        project_id=None,
        rel_dir=".colab_relay",
        default_gpu="L4",
        mount_drive=False,
        setup_script="",
    ):
        root = os.path.abspath(os.path.expanduser(project_path))
        if not os.path.isdir(root):
            raise FileNotFoundError(f"Project directory does not exist: {root}")
        pid = project_id or re.sub(r"[^A-Za-z0-9_-]", "_", os.path.basename(root))
        if not NAME_RE.fullmatch(pid):
            raise ValueError(f"Invalid project_id {pid!r}")
        link = os.path.join(self.projects_dir, pid)
        if os.path.islink(link) or os.path.exists(link):
            if os.path.islink(link):
                os.unlink(link)
            else:
                raise RuntimeError(f"Refusing to overwrite non-symlink {link}")
        os.symlink(root, link)
        conf_lines = [
            f"DIR={rel_dir}",
            f"DEFAULT_GPU={default_gpu.upper()}",
            f"MOUNT_DRIVE={1 if mount_drive else 0}",
            f"SETUP={setup_script}",
        ]
        atomic_write(os.path.join(self.projects_dir, f"{pid}.conf"), "\n".join(conf_lines) + "\n")

        target_dir = os.path.join(root, rel_dir)
        for sub in ("outbox", "inbox", "state"):
            os.makedirs(os.path.join(target_dir, sub), exist_ok=True)
        for helper in ("make_batch.py", "pack.py"):
            src = os.path.join(self.lib_dir, helper)
            if os.path.isfile(src):
                shutil.copy2(src, os.path.join(target_dir, helper))
        excl_path = os.path.join(target_dir, "rsync_exclude")
        if not os.path.isfile(excl_path):
            atomic_write(excl_path, "\n".join(DEFAULT_EXCLUDES) + "\n")
        return {"project_id": pid, "root": root, "relay_dir": target_dir}

    # --- Colab CLI wrapper ---
    def run_colab(self, args, timeout=120, auth_mode=None, extra_env=None):
        caps = self.load_caps()
        auth = auth_mode or caps["AUTH_MODE"]
        cmd = [colab_bin(), "--config", self.sessions_cfg, "--auth", auth] + list(args)
        env = os.environ.copy()
        req_to = min(90, max(30, int(timeout) - 30))
        env.setdefault("REQUEST_TIMEOUT", str(req_to))
        if extra_env:
            for k, v in extra_env.items():
                env[str(k)] = str(v)
        proc = subprocess.Popen(
            cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            start_new_session=True,
        )
        try:
            out, err = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, OSError):
                pass
            out, err = "", ""
            try:
                out, err = proc.communicate(timeout=5)
            except Exception:
                pass
            raise subprocess.TimeoutExpired(cmd, timeout, output=out, stderr=err)
        return subprocess.CompletedProcess(cmd, proc.returncode, out, err)

    def fetch_live_usage(self):
        """Query balance, hourly burn rate, active count, and eligibleGpus/eligibleTpus."""
        cbin = colab_bin()
        caps = self.load_caps()
        # Use colab_cli's Python directly for rich /tun/m/ccu-info (includes eligibleGpus & eligibleTpus)
        # when running against the real installed CLI (not a custom mock COLAB_BIN in tests).
        tool_py = colab_tool_python()
        if tool_py:
            snippet = (
                "import json, os\n"
                "from colab_cli.auth import AuthProvider\n"
                "from colab_cli.common import state, setup_logging\n"
                f"state.config_path = {self.sessions_cfg!r}\n"
                f"state.auth_provider = AuthProvider({caps['AUTH_MODE'].lower()!r})\n"
                "setup_logging(False)\n"
                "r = state.client.session.request('GET', 'https://colab.research.google.com/tun/m/ccu-info', "
                "params={'authuser': '0'}, headers={'Accept': 'application/json', 'X-Colab-Client-Agent': 'colab-cli'}, timeout=20)\n"
                "r.raise_for_status()\n"
                "b = r.text[5:] if r.text.startswith(\")]}'\\n\") else r.text\n"
                "print('CR_CCU:' + json.dumps(json.loads(b)))\n"
            )
            try:
                proc = subprocess.run(
                    [tool_py, "-c", snippet],
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=30,
                    start_new_session=True,
                )
                if proc.returncode == 0:
                    for ln in proc.stdout.splitlines():
                        if ln.startswith("CR_CCU:"):
                            d = json.loads(ln[len("CR_CCU:") :])
                            return {
                                "ok": True,
                                "balance": float(d.get("currentBalance", d.get("paidComputeUnitsBalance", 0.0))),
                                "rate_hr": float(d.get("consumptionRateHourly", 0.0)),
                                "assignments": int(d.get("assignmentsCount", 0)),
                                "eligible_gpus": [str(x).upper() for x in (d.get("eligibleGpus") or [])],
                                "eligible_tpus": [str(x).upper() for x in (d.get("eligibleTpus") or [])],
                            }
            except Exception:
                pass

        try:
            proc = self.run_colab(["usage"], timeout=30)
        except Exception as e:
            return {
                "ok": False,
                "error": str(e),
                "balance": None,
                "rate_hr": None,
                "assignments": None,
                "eligible_gpus": [],
                "eligible_tpus": [],
            }
        if proc.returncode != 0:
            return {
                "ok": False,
                "error": (proc.stderr or proc.stdout).strip()[:300],
                "balance": None,
                "rate_hr": None,
                "assignments": None,
                "eligible_gpus": [],
                "eligible_tpus": [],
            }
        bal, rate, cnt = None, None, None
        egpus, etpus = [], []
        for line in proc.stdout.splitlines():
            m_b = re.search(r"Current balance:\s*([0-9.]+)", line)
            if m_b:
                bal = float(m_b.group(1))
            m_r = re.search(r"Usage rate:\s*([0-9.]+)", line)
            if m_r:
                rate = float(m_r.group(1))
            m_a = re.search(r"Active assignments:\s*([0-9]+)", line)
            if m_a:
                cnt = int(m_a.group(1))
            m_eg = re.search(r"Eligible GPUs:\s*(.+)", line)
            if m_eg:
                egpus = [x.strip().upper() for x in m_eg.group(1).split(",") if x.strip()]
            m_et = re.search(r"Eligible TPUs:\s*(.+)", line)
            if m_et:
                etpus = [x.strip().upper() for x in m_et.group(1).split(",") if x.strip()]
        return {
            "ok": True,
            "balance": bal,
            "rate_hr": rate,
            "assignments": cnt,
            "eligible_gpus": egpus,
            "eligible_tpus": etpus,
        }

    def fetch_live_sessions(self):
        try:
            proc = self.run_colab(["sessions"], timeout=30)
        except Exception as e:
            return None, str(e)
        if proc.returncode != 0:
            return None, (proc.stderr or proc.stdout).strip()[:300]
        sessions = []
        for line in proc.stdout.splitlines():
            line = line.strip()
            if "No active sessions" in line or not line.startswith("["):
                continue
            m = SESSION_LINE_RE.match(line)
            if m:
                sessions.append(
                    {
                        "name": m.group("name").strip(),
                        "endpoint": m.group("endpoint").strip(),
                        "hardware": m.group("hw").strip().upper(),
                        "raw": line,
                    }
                )
        return sessions, ""

    def get_api_snapshot(self, need_fresh, caps, now_ts):
        cached = read_json(self.api_cache_path, None)
        if (
            not need_fresh
            and cached
            and (now_ts - cached.get("ts", 0)) < caps["IDLE_API_REFRESH_SEC"]
            and cached.get("live_usage", {}).get("ok")
        ):
            return cached["live_usage"], cached.get("live_sessions"), cached.get("sess_err", "")
        live_usage = self.fetch_live_usage()
        live_sessions, sess_err = self.fetch_live_sessions()
        atomic_write_json(
            self.api_cache_path,
            {"ts": now_ts, "live_usage": live_usage, "live_sessions": live_sessions, "sess_err": sess_err},
        )
        return live_usage, live_sessions, sess_err

    def _record_runtime_id(self, sess_name, runtime_id):
        if not sess_name or not runtime_id:
            return
        mapping = read_json(self.runtime_ids_path, {})
        mapping[sess_name] = runtime_id
        atomic_write_json(self.runtime_ids_path, mapping)

    def _pop_runtime_id(self, sess_name):
        mapping = read_json(self.runtime_ids_path, {})
        rid = mapping.pop(sess_name, None)
        if rid is not None:
            atomic_write_json(self.runtime_ids_path, mapping)
        return rid

    def stop_vm(self, sess_or_endpoint, reason=""):
        self.log(f"Stopping Colab session '{sess_or_endpoint}' ({reason})")
        stop_ok = False
        try:
            proc = self.run_colab(["stop", "-s", sess_or_endpoint], timeout=45)
            if proc.returncode == 0:
                stop_ok = True
            else:
                self.log(f"Warning on colab stop {sess_or_endpoint}: {(proc.stderr or proc.stdout).strip()[:200]}")
        except Exception as e:
            self.log(f"Exception stopping {sess_or_endpoint}: {e}")

        rid = self._pop_runtime_id(sess_or_endpoint)
        tool_py = colab_tool_python()
        if rid and not stop_ok and tool_py:
            caps = self.load_caps()
            project = caps.get("PUBLIC_API_PROJECT", "")
            helper = os.path.join(self.lib_dir, "public_api_assign.py")
            if project and os.path.isfile(helper):
                self.log(f"Fallback Public API delete for runtime '{rid}' ({sess_or_endpoint})")
                try:
                    subprocess.run(
                        [
                            tool_py,
                            helper,
                            "delete",
                            "--config",
                            self.sessions_cfg,
                            "--auth",
                            caps["AUTH_MODE"],
                            "--project",
                            project,
                            "--runtime-id",
                            rid,
                        ],
                        stdin=subprocess.DEVNULL,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.PIPE,
                        text=True,
                        timeout=45,
                        start_new_session=True,
                    )
                except Exception as e:
                    self.log(f"Exception on Public API delete {rid}: {e}")

    # --- Ledger & Accounting ---
    def record_ledger(self, project_id, batch_name, submitted_ts, ended_ts, accel, bound_cu, used_cu, final_state):
        exists = os.path.isfile(self.ledger_path)
        with open(self.ledger_path, "a", encoding="utf-8") as f:
            if not exists:
                f.write("batch\tsubmitted_ts\tended_ts\taccelerator\tbound_cu\tused_cu\tstate\n")
            f.write(
                f"{project_id}/{batch_name}\t{submitted_ts:.1f}\t{ended_ts:.1f}\t{accel}\t"
                f"{bound_cu:.4f}\t{used_cu:.4f}\t{final_state}\n"
            )

    def ledger_totals(self, now_ts=None):
        now_ts = now_ts or time.time()
        day_cu, month_cu = 0.0, 0.0
        if not os.path.isfile(self.ledger_path):
            return day_cu, month_cu
        with open(self.ledger_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("batch\t") or not line.strip():
                    continue
                parts = line.strip().split("\t")
                if len(parts) < 6:
                    continue
                try:
                    ended_ts = float(parts[2])
                    used_cu = float(parts[5])
                except ValueError:
                    continue
                age = now_ts - ended_ts
                if age <= 86400:
                    day_cu += used_cu
                if age <= 30 * 86400:
                    month_cu += used_cu
        return day_cu, month_cu

    def compute_active_usage(self, rstate, now_ts=None, exclude_batch_key=None):
        """Return (consumed_so_far_cu, remaining_reserved_cu, active_vm_count)."""
        now_ts = now_ts or time.time()
        consumed, reserved, vms = 0.0, 0.0, 0
        for b_key, b in rstate.get("batches", {}).items():
            if b_key == exclude_batch_key or b["state"] not in ("RUNNING", "QUEUED"):
                continue
            rate = cu_rate_for(b["accelerator"], b.get("high_mem", False))
            wall_h = b["walltime_sec"] / 3600.0
            for tinfo in b.get("tasks", {}).values():
                st = tinfo["state"]
                if st == "PENDING":
                    reserved += wall_h * rate
                elif st == "RUNNING":
                    vms += 1
                    el_h = max(0.0, (now_ts - tinfo["started_ts"]) / 3600.0)
                    consumed += el_h * rate
                    reserved += max(0.0, wall_h - el_h) * rate
                elif st in ("DONE", "FAILED", "TIMEOUT", "CANCELLED"):
                    consumed += tinfo.get("used_cu", 0.0)
        return consumed, reserved, vms

    def check_spec_against_caps(self, accel, high_mem, n_tasks, walltime_sec, caps, day_hist, month_hist, act_cons, act_res, live_usage):
        """Return (ok: bool, bound_cu: float, reason_if_not_ok: str)."""
        bound = n_tasks * (walltime_sec / 3600.0) * cu_rate_for(accel, high_mem)
        if accel not in caps["ALLOWED_ACCELERATORS"]:
            return False, bound, f"Accelerator {accel} not in ALLOWED_ACCELERATORS ({','.join(sorted(caps['ALLOWED_ACCELERATORS']))})"
        if walltime_sec > caps["MAX_TIME_SEC"]:
            return False, bound, f"Walltime {walltime_sec}s exceeds MAX_TIME {caps['MAX_TIME']}"
        if bound > caps["MAX_BATCH_CU"]:
            return False, bound, f"Batch bound {bound:.2f} CU ({accel}) exceeds MAX_BATCH_CU {caps['MAX_BATCH_CU']:.2f}"
        if day_hist + act_cons + act_res + bound > caps["MAX_DAY_CU"]:
            return False, bound, f"24h CU bound ({day_hist + act_cons + act_res + bound:.1f}) > MAX_DAY_CU ({caps['MAX_DAY_CU']:.1f})"
        if month_hist + act_cons + act_res + bound > caps["MAX_ROLLING_30D_CU"]:
            return False, bound, f"30d CU bound ({month_hist + act_cons + act_res + bound:.1f}) > MAX_ROLLING_30D_CU ({caps['MAX_ROLLING_30D_CU']:.1f})"
        if (
            accel != "CPU"
            and caps["MIN_ACCOUNT_CU_RESERVE"] > 0
            and live_usage.get("balance") is not None
            and (live_usage["balance"] - act_res) < caps["MIN_ACCOUNT_CU_RESERVE"]
        ):
            return (
                False,
                bound,
                f"Account balance {live_usage['balance']:.1f} CU (minus {act_res:.1f} reserved) "
                f"below MIN_ACCOUNT_CU_RESERVE ({caps['MIN_ACCOUNT_CU_RESERVE']:.1f})",
            )
        if not live_usage.get("ok") and accel != "CPU":
            return False, bound, f"Colab CLI auth/usage check failed: {live_usage.get('error', 'unauthenticated')}"
        return True, bound, ""

    # --- Descriptor Parsing ---
    def parse_batch_descriptor(self, proj, batch_name, caps):
        if not NAME_RE.fullmatch(batch_name):
            raise ValueError(f"Invalid batch name {batch_name!r}")
        b_path = os.path.join(proj["dir"], "outbox", f"{batch_name}.batch")
        j_path = os.path.join(proj["dir"], "outbox", f"{batch_name}.json")
        if not os.path.isfile(j_path):
            raise ValueError(f"Missing {batch_name}.json next to {batch_name}.batch")
        kv = parse_kv_file(b_path)
        with open(j_path, "r", encoding="utf-8") as f:
            payload = json.load(f)

        mode = kv.get("MODE", payload.get("mode", "configs")).lower()
        if mode not in ("configs", "script"):
            raise ValueError(f"Unsupported MODE={mode!r}")

        if mode == "configs":
            cfgs = payload.get("configs")
            if not isinstance(cfgs, list) or not cfgs:
                raise ValueError("configs mode requires non-empty 'configs' list in .json")
            n_configs = int(kv.get("N_CONFIGS", len(cfgs)))
            per_task = int(kv.get("PER_TASK", n_configs))
        else:
            if not payload.get("command"):
                raise ValueError("script mode requires non-empty 'command' in .json")
            n_configs = 1
            per_task = 1

        if n_configs < 1 or per_task < 1:
            raise ValueError("N_CONFIGS and PER_TASK must be >= 1")
        tasks = -(-n_configs // per_task)
        time_str = kv.get("TIME", "01:00:00")
        walltime_sec = parse_hms(time_str)
        throttle = max(1, int(kv.get("THROTTLE", "2")))
        high_mem = kv.get("HIGH_MEM", "0") == "1"

        # Fix #4: Explicit MOUNT_DRIVE in .batch (or non-null mount_drive in .json) overrides project default!
        if "MOUNT_DRIVE" in kv:
            mount_drive = kv["MOUNT_DRIVE"] == "1"
        elif "mount_drive" in payload and payload["mount_drive"] is not None:
            mount_drive = bool(payload["mount_drive"])
        else:
            mount_drive = bool(proj["mount_drive"])

        keep_warm_req = max(0, int(kv.get("KEEP_WARM_SEC", str(caps["DEFAULT_IDLE_TTL_SEC"]))))
        keep_warm_sec = min(keep_warm_req, caps["MAX_IDLE_TTL_SEC"])

        def_gpu = (proj["default_gpu"] or caps["DEFAULT_GPU"]).upper()
        tpu_raw = kv.get("TPU", "").upper()
        gpu_raw = kv.get("GPU", "CPU").upper()
        if tpu_raw:
            accel, hw_kind, _ = parse_accel_candidate(tpu_raw, default_gpu=def_gpu, default_high_mem=high_mem)
        else:
            accel, hw_kind, _ = parse_accel_candidate(gpu_raw, default_gpu=def_gpu, default_high_mem=high_mem)

        # Fix #2: Parse GPU_FALLBACK chain
        fb_raw = kv.get("GPU_FALLBACK", "")
        if fb_raw:
            fb_tokens = [x.strip() for x in fb_raw.split(",") if x.strip()]
        else:
            fb_tokens = [str(x).strip() for x in (payload.get("gpu_fallback") or []) if str(x).strip()]

        candidates = [{"accelerator": accel, "hw_kind": hw_kind, "high_mem": high_mem}]
        dropped_fallbacks = []
        primary_rate = cu_rate_for(accel, high_mem)
        allow_higher = bool(caps.get("ALLOW_HIGHER_TIER_FALLBACK", False))
        seen = {(accel, high_mem)}
        for tok in fb_tokens:
            c_acc, c_kind, c_hm = parse_accel_candidate(tok, default_gpu=def_gpu, default_high_mem=False)
            if (c_acc, c_hm) not in seen:
                seen.add((c_acc, c_hm))
                c_rate = cu_rate_for(c_acc, c_hm)
                if not allow_higher and c_rate > primary_rate:
                    dropped_fallbacks.append(f"{c_acc}{':hm' if c_hm else ''} ({c_rate:.2f} > {primary_rate:.2f} CU/hr)")
                    continue
                candidates.append({"accelerator": c_acc, "hw_kind": c_kind, "high_mem": c_hm})

        rate = cu_rate_for(accel, high_mem)
        bound_cu = tasks * (walltime_sec / 3600.0) * rate
        return {
            "project_id": proj["id"],
            "name": batch_name,
            "mode": mode,
            "n_configs": n_configs,
            "per_task": per_task,
            "n_tasks": tasks,
            "time_str": time_str,
            "walltime_sec": walltime_sec,
            "throttle": throttle,
            "requested_accelerator": accel,
            "requested_high_mem": high_mem,
            "accelerator": accel,
            "hw_kind": hw_kind,
            "high_mem": high_mem,
            "candidates": candidates,
            "dropped_fallbacks": dropped_fallbacks,
            "mount_drive": mount_drive,
            "keep_warm_sec": keep_warm_sec,
            "bound_cu": bound_cu,
        }

    # --- Code Tarball & Remote Bootstrap ---
    def build_payload_tar(self, proj, b_meta, task_id, out_tar_path, caps):
        excl_file = os.path.join(proj["dir"], "rsync_exclude")
        patterns = list(DEFAULT_EXCLUDES)
        if os.path.isfile(excl_file):
            with open(excl_file, "r", encoding="utf-8") as f:
                for line in f:
                    s = line.strip()
                    if s and not s.startswith("#"):
                        patterns.append(s)

        def is_excluded(rel_path):
            parts = rel_path.split(os.sep)
            base = parts[-1]
            for pat in patterns:
                if fnmatch.fnmatch(rel_path, pat) or fnmatch.fnmatch(base, pat):
                    return True
                for p in parts:
                    if fnmatch.fnmatch(p, pat):
                        return True
            return False

        code_buf = io.BytesIO()
        with tarfile.open(fileobj=code_buf, mode="w:gz") as ctar:
            for dirpath, dirnames, filenames in os.walk(proj["root"]):
                rel_dir = os.path.relpath(dirpath, proj["root"])
                if rel_dir == ".":
                    rel_dir = ""
                dirnames[:] = [
                    d for d in dirnames if not is_excluded(os.path.join(rel_dir, d) if rel_dir else d)
                ]
                for fn in filenames:
                    rel_f = os.path.join(rel_dir, fn) if rel_dir else fn
                    if is_excluded(rel_f):
                        continue
                    full_f = os.path.join(dirpath, fn)
                    if os.path.isfile(full_f) and not os.path.islink(full_f):
                        ctar.add(full_f, arcname=rel_f)
        code_bytes = code_buf.getvalue()

        j_path = os.path.join(proj["dir"], "outbox", f"{b_meta['name']}.json")
        with open(j_path, "r", encoding="utf-8") as f:
            batch_payload = json.load(f)

        # Fix #5: Merge whitelisted ~/colab-relay/secrets.env under explicit batch env
        merged_env = self.load_secrets(caps)
        for k, v in (batch_payload.get("env") or {}).items():
            merged_env[str(k)] = str(v)

        job_id = f"{b_meta['name']}_t{task_id}"
        job_spec = {
            "job_id": job_id,
            "project_id": proj["id"],
            "batch_name": b_meta["name"],
            "task_id": task_id,
            "mode": b_meta["mode"],
            "per_task": b_meta["per_task"],
            "deadline_sec": int(b_meta["walltime_sec"] * 0.85),
            "repo_subpath": f"workspaces/{proj['id']}",
            "cache_subpath": ".colab_relay_cache",
            "setup_script": proj["setup_script"],
            "pip_packages": batch_payload.get("pip_packages") or [],
            "setup_commands": batch_payload.get("setup_commands") or [],
            "command": batch_payload.get("command"),
            "env": merged_env,
            "pull_globs": batch_payload.get("pull_globs") or [],
            "workdir": batch_payload.get("workdir") or "",
        }

        with tarfile.open(out_tar_path, mode="w:gz") as ptar:
            ti = tarfile.TarInfo("code.tar.gz")
            ti.size = len(code_bytes)
            ptar.addfile(ti, io.BytesIO(code_bytes))

            spec_bytes = json.dumps(job_spec, indent=2).encode("utf-8")
            ti_s = tarfile.TarInfo("job_spec.json")
            ti_s.mode = 0o600
            ti_s.size = len(spec_bytes)
            ptar.addfile(ti_s, io.BytesIO(spec_bytes))

            ptar.add(j_path, arcname="batch.json")
            ptar.add(os.path.join(self.remote_dir, "run_batch.py"), arcname="run_batch.py")
            ptar.add(os.path.join(self.remote_dir, "worker.py"), arcname="worker.py")

    def _try_adopt_orphan(self, sess_name, accel, exclude_endpoints, caps):
        """Issue #398 recovery: check /tun/m/assignments after a 30s 503/timeout and adopt a newly created match."""
        helper = os.path.join(self.lib_dir, "public_api_assign.py")
        tool_py = colab_tool_python()
        if not tool_py or not os.path.isfile(helper):
            return None
        try:
            proc = subprocess.run(
                [
                    tool_py,
                    helper,
                    "adopt",
                    "--config",
                    self.sessions_cfg,
                    "--auth",
                    caps["AUTH_MODE"],
                    "--session",
                    sess_name,
                    "--accelerator",
                    accel,
                    "--exclude-endpoints",
                    ",".join(sorted(exclude_endpoints or set())),
                ],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=30,
                start_new_session=True,
            )
            for ln in (proc.stdout or "").splitlines():
                if ln.startswith("CR_ADOPT:"):
                    info = json.loads(ln[len("CR_ADOPT:") :])
                    if info.get("ok"):
                        return info
        except Exception:
            pass
        return None

    def try_allocate_single_spec(self, proj, b_name, cand, caps=None, known_endpoints=None):
        caps = caps or self.load_caps()
        short_p = re.sub(r"[^a-z0-9]", "", proj["id"].lower())[:8] or "job"
        rand_hex = os.urandom(3).hex()
        sess_name = f"cr_{short_p}_{rand_hex}"
        accel = cand["accelerator"]
        hw_kind = cand["hw_kind"]
        high_mem = bool(cand.get("high_mem"))
        label = f"{accel}{':hm' if high_mem else ''}"
        variant = "TPU" if hw_kind == "TPU" else ("GPU" if hw_kind == "GPU" else "DEFAULT")

        # 1. Preferred async path: Colab Public API (POST /v1beta/runtimes + :wait polling)
        project_id = caps.get("PUBLIC_API_PROJECT", "")
        helper = os.path.join(self.lib_dir, "public_api_assign.py")
        tool_py = colab_tool_python()
        if project_id and tool_py and os.path.isfile(helper):
            self.log(f"Allocating Colab VM '{sess_name}' ({accel}, high_mem={high_mem}, via=public_api)...", proj["dir"])
            cmd = [
                tool_py,
                helper,
                "create",
                "--config",
                self.sessions_cfg,
                "--auth",
                caps["AUTH_MODE"],
                "--project",
                project_id,
                "--session",
                sess_name,
                "--variant",
                variant,
                "--accelerator",
                accel,
                "--timeout",
                "240",
            ]
            if high_mem:
                cmd.append("--high-mem")
            try:
                proc = subprocess.run(
                    cmd,
                    stdin=subprocess.DEVNULL,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                    timeout=270,
                    start_new_session=True,
                )
            except subprocess.TimeoutExpired:
                kind, detail = classify_assign_error("TIMED_OUT: public API create timed out after 270s", timed_out=True)
                raise AllocationFailure(kind, f"{label}: {detail}")

            info = None
            for ln in (proc.stdout or "").splitlines():
                if ln.startswith("CR_PUBLIC_ASSIGN:"):
                    try:
                        info = json.loads(ln[len("CR_PUBLIC_ASSIGN:") :])
                    except Exception:
                        info = None
            if info and info.get("ok"):
                self._record_runtime_id(sess_name, info.get("runtime_id"))
                self.log(
                    f"[public-api] Allocated '{sess_name}' -> {info.get('endpoint')} "
                    f"({info.get('accelerator')}, {info.get('machine_shape')}) in {info.get('elapsed_s')}s",
                    proj["dir"],
                )
                return sess_name
            if info:
                reason = str(info.get("reason") or "UNKNOWN")
                msg = str(info.get("message") or "")
                if reason in ("SERVICE_DISABLED", "USER_PROJECT_DENIED"):
                    self.log(f"[public-api] {reason} on project {project_id}; falling back to /tun/m/assign...", proj["dir"])
                else:
                    kind, detail = classify_assign_error(f"{reason}: {msg}", timed_out=(reason == "TIMED_OUT"))
                    raise AllocationFailure(kind, f"{label}: {detail}")
            else:
                raw_err = (proc.stderr or "") + "\n" + (proc.stdout or "")
                kind, detail = classify_assign_error(raw_err, timed_out=False)
                raise AllocationFailure(kind, f"{label}: {detail}")

        # 2. Tunnel fallback path (`colab new`) with Issue #398 post-503/timeout orphan reconciliation
        args = ["new", "-s", sess_name]
        if hw_kind == "GPU":
            args += ["--gpu", accel]
        elif hw_kind == "TPU":
            args += ["--tpu", accel.lower()]
        if high_mem:
            args.append("--high-mem")

        before_eps = set(known_endpoints or set())
        if known_endpoints is None and not os.environ.get("COLAB_BIN"):
            cur_sess, _ = self.fetch_live_sessions()
            before_eps = {s["endpoint"] for s in (cur_sess or []) if s.get("endpoint")}

        self.log(f"Allocating Colab VM '{sess_name}' ({accel}, high_mem={high_mem}, via=tunnel)...", proj["dir"])
        # Disable colab_cli's 192s internal retry loop so each attempt returns the true HTTP error in ~31s.
        try:
            proc = self.run_colab(
                args,
                timeout=75,
                extra_env={"COLAB_CLI_ASSIGN_RETRIES": "0", "COLAB_CLI_REQUEST_TIMEOUT": "45"},
            )
        except subprocess.TimeoutExpired:
            time.sleep(4.0)
            adopted = self._try_adopt_orphan(sess_name, accel, before_eps, caps)
            if adopted:
                self.log(
                    f"[reconciled] Adopted runtime '{adopted.get('endpoint')}' as '{sess_name}' after tunnel timeout",
                    proj["dir"],
                )
                return sess_name
            kind, detail = classify_assign_error("", timed_out=True)
            raise AllocationFailure(kind, f"{label}: {detail}")

        if proc.returncode != 0:
            raw_err = (proc.stderr or "") + "\n" + (proc.stdout or "")
            kind, detail = classify_assign_error(raw_err, timed_out=False)
            if kind == "HTTP_503":
                time.sleep(4.0)
                adopted = self._try_adopt_orphan(sess_name, accel, before_eps, caps)
                if adopted:
                    self.log(
                        f"[reconciled] Adopted runtime '{adopted.get('endpoint')}' as '{sess_name}' after tunnel 503",
                        proj["dir"],
                    )
                    return sess_name
            raise AllocationFailure(kind, f"{label}: {detail}")
        return sess_name

    def acquire_vm(self, proj, b_state, warm_pool, live_sessions, caps, day_hist, month_hist, act_cons, act_res, live_usage):
        live_names = {s["name"] for s in (live_sessions or [])}
        candidates = b_state.get("candidates") or [
            {
                "accelerator": b_state["accelerator"],
                "hw_kind": b_state.get("hw_kind", hw_kind_for(b_state["accelerator"])),
                "high_mem": b_state.get("high_mem", False),
            }
        ]

        req_acc = b_state.get("requested_accelerator", b_state["accelerator"])
        req_hm = bool(b_state.get("requested_high_mem", b_state.get("high_mem", False)))
        req_rate = cu_rate_for(req_acc, req_hm)
        allow_higher = bool(caps.get("ALLOW_HIGHER_TIER_FALLBACK", False))

        # 1. Check warm pool across eligible candidates first
        for cand in candidates:
            c_acc, c_hm = cand["accelerator"], bool(cand.get("high_mem"))
            if not allow_higher and (c_acc, c_hm) != (req_acc, req_hm) and cu_rate_for(c_acc, c_hm) > req_rate:
                continue
            ok_cap, c_bound, _ = self.check_spec_against_caps(
                c_acc, c_hm, b_state["n_tasks"], b_state["walltime_sec"], caps, day_hist, month_hist, act_cons, act_res, live_usage
            )
            if not ok_cap:
                continue
            for sess_name, w in list(warm_pool.items()):
                if (
                    w.get("project_id") == proj["id"]
                    and w.get("accelerator") == c_acc
                    and bool(w.get("high_mem")) == c_hm
                ):
                    if live_sessions is not None and sess_name not in live_names:
                        warm_pool.pop(sess_name, None)
                        continue
                    warm_pool.pop(sess_name, None)
                    b_state["accelerator"] = c_acc
                    b_state["hw_kind"] = cand["hw_kind"]
                    b_state["high_mem"] = c_hm
                    b_state["bound_cu"] = c_bound
                    self.log(f"Reusing warm VM '{sess_name}' ({c_acc}) for {proj['id']}/{b_state['name']}", proj["dir"])
                    return sess_name, bool(w.get("drive_mounted")), True

        # 2. Try fresh allocation across candidate fallback chain
        tried_notes = []
        eligible_gpus = set(live_usage.get("eligible_gpus") or [])
        eligible_tpus = set(live_usage.get("eligible_tpus") or [])
        known_eps = {s["endpoint"] for s in (live_sessions or []) if s.get("endpoint")}

        for idx, cand in enumerate(candidates):
            c_acc, c_kind, c_hm = cand["accelerator"], cand["hw_kind"], bool(cand.get("high_mem"))
            label = f"{c_acc}{':hm' if c_hm else ''}"

            if not allow_higher and (c_acc, c_hm) != (req_acc, req_hm) and cu_rate_for(c_acc, c_hm) > req_rate:
                tried_notes.append(f"{label} (blocked: higher tier than {req_acc}; ALLOW_HIGHER_TIER_FALLBACK=0)")
                continue

            if c_kind == "GPU" and eligible_gpus and c_acc not in eligible_gpus:
                tried_notes.append(f"{label} (not in account eligibleGpus)")
                continue
            if c_kind == "TPU" and eligible_tpus and c_acc not in eligible_tpus:
                tried_notes.append(f"{label} (not in account eligibleTpus)")
                continue

            ok_cap, c_bound, cap_reason = self.check_spec_against_caps(
                c_acc, c_hm, b_state["n_tasks"], b_state["walltime_sec"], caps, day_hist, month_hist, act_cons, act_res, live_usage
            )
            if not ok_cap:
                tried_notes.append(f"{label} (skipped: {cap_reason})")
                continue

            try:
                sess_name = self.try_allocate_single_spec(proj, b_state["name"], cand, caps=caps, known_endpoints=known_eps)
                if (c_acc, c_hm) != (b_state["accelerator"], bool(b_state.get("high_mem"))):
                    self.log(
                        f"[gpu-fallback] {proj['id']}/{b_state['name']} fell back from "
                        f"{b_state['requested_accelerator']} -> {label} (bound={c_bound:.2f} CU)",
                        proj["dir"],
                    )
                b_state["accelerator"] = c_acc
                b_state["hw_kind"] = c_kind
                b_state["high_mem"] = c_hm
                b_state["bound_cu"] = c_bound
                return sess_name, False, False
            except AllocationFailure as af:
                # Account-wide errors (HTTP 412 session limit, outcome=5 rate limit) must NOT try further candidates.
                if af.kind in ("RATE_LIMITED", "HTTP_412"):
                    raise
                tried_notes.append(af.detail)
                if idx + 1 < len(candidates):
                    self.log(f"[gpu-fallback] {af.detail}; trying next fallback candidate...", proj["dir"])

        summary = "; ".join(tried_notes) if tried_notes else "no eligible candidate accelerators"
        raise AllocationFailure("HTTP_503", summary)

    def ensure_drive_mounted(self, sess_name, already_mounted):
        if already_mounted:
            return True, ""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(
                "import os, sys; croot = os.environ.get('COLAB_VM_CONTENT_ROOT', '/content'); "
                "sys.exit(0 if os.path.isdir(os.path.join(croot, 'drive/MyDrive')) else 1)\n"
            )
            chk_path = tf.name
        try:
            chk = self.run_colab(["exec", "-s", sess_name, "-f", chk_path, "--timeout", "30"], timeout=45)
            if chk.returncode == 0:
                return True, ""
        except subprocess.TimeoutExpired:
            return False, "drivemount check timed out"
        finally:
            os.unlink(chk_path)

        try:
            proc = self.run_colab(["drivemount", "-s", sess_name, "/content/drive"], timeout=60)
        except subprocess.TimeoutExpired:
            return False, "drivemount timed out"
        combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as tf:
            tf.write(
                "import os, sys; croot = os.environ.get('COLAB_VM_CONTENT_ROOT', '/content'); "
                "sys.exit(0 if os.path.isdir(os.path.join(croot, 'drive/MyDrive')) else 1)\n"
            )
            chk_path = tf.name
        try:
            chk2 = self.run_colab(["exec", "-s", sess_name, "-f", chk_path, "--timeout", "30"], timeout=45)
            if chk2.returncode == 0:
                return True, ""
        except subprocess.TimeoutExpired:
            return False, "drivemount post-check timed out"
        finally:
            os.unlink(chk_path)
        return False, combined[:600]

    def _warmup_kernel(self, sess_name, caps, proj_dir=None):
        """Pre-warm kernel WebSocket with bounded timeout before `colab exec` (up to 2 attempts on same VM)."""
        helper = os.path.join(self.lib_dir, "public_api_assign.py")
        tool_py = colab_tool_python()
        if not tool_py or not os.path.isfile(helper):
            return None

        attempts = [
            {"reset": False, "ws_timeout": 90, "exec_timeout": 30, "sub_timeout": 135},
            {"reset": True, "ws_timeout": 60, "exec_timeout": 30, "sub_timeout": 105},
        ]
        last_err = "unknown"
        for idx, cfg in enumerate(attempts):
            if idx > 0:
                live_sessions, sess_err = self.fetch_live_sessions()
                if live_sessions is not None and sess_name not in {s["name"] for s in live_sessions}:
                    raise RuntimeError(f"kernel warmup aborted: session '{sess_name}' no longer active on server")
                if sess_err:
                    self.log(f"[kernel-warmup] warning checking liveness for '{sess_name}': {_redact_snippet(sess_err, 200)}", proj_dir)

            cmd = [
                tool_py,
                helper,
                "warmup",
                "--config",
                self.sessions_cfg,
                "--auth",
                caps["AUTH_MODE"],
                "--session",
                sess_name,
                "--ws-timeout",
                str(cfg["ws_timeout"]),
                "--exec-timeout",
                str(cfg["exec_timeout"]),
            ]
            if cfg["reset"]:
                cmd.append("--reset-kernel")

            proc = subprocess.Popen(
                cmd,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                start_new_session=True,
            )
            try:
                out, err = proc.communicate(timeout=cfg["sub_timeout"])
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except (ProcessLookupError, OSError):
                    pass
                out, err = "", ""
                try:
                    out, err = proc.communicate(timeout=5)
                except Exception:
                    pass
                last_err = (
                    f"attempt {idx + 1} timed out after {cfg['sub_timeout']}s "
                    f"(stderr={_redact_snippet(err, 200)} stdout={_redact_snippet(out, 200)})"
                )
                self.log(f"[kernel-warmup] '{sess_name}' {last_err}", proj_dir)
                continue

            info = None
            for ln in (out or "").splitlines():
                if ln.startswith("CR_WARMUP:"):
                    try:
                        info = json.loads(ln[len("CR_WARMUP:") :])
                    except Exception:
                        info = None
            if proc.returncode == 0 and info and info.get("ok"):
                self.log(
                    f"[kernel-warmup] '{sess_name}' ready in {info.get('elapsed_s')}s "
                    f"(attempt={idx + 1}, connect={info.get('connect_s')}s, exec={info.get('exec_s')}s, "
                    f"kernel={info.get('kernel_id')})",
                    proj_dir,
                )
                return info

            if info:
                last_err = (
                    f"attempt {idx + 1} failed in phase={info.get('phase')} "
                    f"after {info.get('elapsed_s')}s: {_redact_snippet(info.get('error', ''), 240)}"
                )
            else:
                last_err = (
                    f"attempt {idx + 1} rc={proc.returncode} "
                    f"(stderr={_redact_snippet(err, 200)} stdout={_redact_snippet(out, 200)})"
                )
            self.log(f"[kernel-warmup] '{sess_name}' {last_err}", proj_dir)

        raise RuntimeError(f"kernel warmup failed on '{sess_name}': {last_err}")

    def launch_task_on_vm(self, proj, b_meta, task_id, sess_name, caps):
        job_id = f"{b_meta['name']}_t{task_id}"
        remote_tar = f"content/_cr_payload_{job_id}.tar.gz"
        with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as tf:
            local_tar = tf.name
        t_up = time.monotonic()
        try:
            self.build_payload_tar(proj, b_meta, task_id, local_tar, caps)
            try:
                up = self.run_colab(["upload", "-s", sess_name, local_tar, remote_tar], timeout=180)
            except subprocess.TimeoutExpired as te:
                raise RuntimeError(
                    f"colab upload timed out after {te.timeout}s "
                    f"(stderr={_redact_snippet(te.stderr, 200)} stdout={_redact_snippet(te.stdout, 200)})"
                )
            if up.returncode != 0:
                raise RuntimeError(f"colab upload failed: {_redact_snippet(up.stderr or up.stdout, 300)}")
        finally:
            if os.path.exists(local_tar):
                os.unlink(local_tar)
        upload_s = time.monotonic() - t_up

        t_warm = time.monotonic()
        self._warmup_kernel(sess_name, caps, proj_dir=proj["dir"])
        warmup_s = time.monotonic() - t_warm

        deadman_ttl = b_meta["walltime_sec"] + caps["MAX_IDLE_TTL_SEC"] + 600
        bootstrap_code = f"""
import json, os, shutil, subprocess, sys, tarfile, time

croot = os.environ.get("COLAB_VM_CONTENT_ROOT", "/content")
payload = os.path.join(croot, "_cr_payload_{job_id}.tar.gz")
job_dir = os.path.join(croot, ".colab_relay/jobs/{job_id}")
repo_dir = os.path.join(croot, "workspaces/{proj['id']}")
os.makedirs(job_dir, exist_ok=True)

with tarfile.open(payload, "r:gz") as tf:
    tf.extractall(job_dir)
os.remove(payload)
try:
    os.chmod(os.path.join(job_dir, "job_spec.json"), 0o600)
except OSError:
    pass

if os.path.isdir(repo_dir):
    shutil.rmtree(repo_dir)
os.makedirs(repo_dir, exist_ok=True)
with tarfile.open(os.path.join(job_dir, "code.tar.gz"), "r:gz") as ctf:
    ctf.extractall(repo_dir)
os.remove(os.path.join(job_dir, "code.tar.gz"))

deadman_path = os.path.join(croot, ".colab_relay/deadman_deadline")
with open(deadman_path, "w") as df:
    df.write(str(time.time() + {deadman_ttl}))

log_f = open(os.path.join(job_dir, "stdout.log"), "wb")
proc = subprocess.Popen(
    [sys.executable, os.path.join(job_dir, "worker.py"), job_dir],
    cwd=repo_dir,
    stdin=subprocess.DEVNULL,
    stdout=log_f,
    stderr=subprocess.STDOUT,
    close_fds=True,
    start_new_session=True,
)
log_f.close()
with open(os.path.join(job_dir, "pid"), "w") as pf:
    pf.write(str(proc.pid))
print(json.dumps({{"launched": True, "pid": proc.pid}}))
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as bsf:
            bsf.write(bootstrap_code)
            bs_path = bsf.name
        t_boot = time.monotonic()
        try:
            try:
                ex = self.run_colab(["exec", "-s", sess_name, "-f", bs_path, "--timeout", "120"], timeout=180)
            except subprocess.TimeoutExpired as te:
                raise RuntimeError(
                    f"bootstrap exec timed out after {te.timeout}s "
                    f"(stderr={_redact_snippet(te.stderr, 250)} stdout={_redact_snippet(te.stdout, 250)})"
                )
            if ex.returncode != 0:
                raise RuntimeError(f"bootstrap exec failed: {_redact_snippet(ex.stderr or ex.stdout, 400)}")
            launched_ok = False
            for ln in reversed((ex.stdout or "").splitlines()):
                ln_s = ln.strip()
                if not ln_s.startswith("{"):
                    continue
                try:
                    parsed = json.loads(ln_s)
                except ValueError:
                    continue
                if isinstance(parsed, dict) and parsed.get("launched") is True:
                    launched_ok = True
                    break
            if not launched_ok:
                raise RuntimeError(
                    f"bootstrap exec did not confirm launch: {_redact_snippet(ex.stdout or ex.stderr, 300)}"
                )
        finally:
            os.unlink(bs_path)
        boot_s = time.monotonic() - t_boot
        self.log(
            f"[launch] {proj['id']}/{b_meta['name']} t{task_id} on '{sess_name}': "
            f"upload={upload_s:.1f}s warmup={warmup_s:.1f}s bootstrap={boot_s:.1f}s",
            proj["dir"],
        )

    def probe_and_pull_task(self, proj, b_state, task_id, tinfo, caps, force_pull_artifacts=False):
        sess_name = tinfo["session"]
        job_id = f"{b_state['name']}_t{task_id}"
        remote_pull = f"content/_cr_pull_{job_id}.tar.gz"
        offset = int(tinfo.get("log_offset", 0))
        pulled = list(tinfo.get("pulled_results", []))
        prev_art_meta = dict(tinfo.get("pulled_artifacts") or {})
        pull_globs = []
        j_path = os.path.join(proj["dir"], "outbox", f"{b_state['name']}.json")
        if os.path.isfile(j_path):
            try:
                with open(j_path, "r", encoding="utf-8") as f:
                    pull_globs = json.load(f).get("pull_globs") or []
            except Exception:
                pull_globs = []

        sync_interval = int(caps.get("ARTIFACT_SYNC_INTERVAL_SEC", 900))
        now_poll = time.time()
        last_sync = float(tinfo.get("last_art_sync_ts", 0.0))
        want_periodic_artifacts = bool(
            pull_globs and (force_pull_artifacts or (sync_interval > 0 and (now_poll - last_sync) >= sync_interval))
        )

        max_art_bytes = int(caps["MAX_ARTIFACT_MB"] * 1024 * 1024)
        probe_code = f"""
import glob, io, json, os, signal, tarfile, time

croot = os.environ.get("COLAB_VM_CONTENT_ROOT", "/content")
job_dir = os.path.join(croot, ".colab_relay/jobs/{job_id}")
repo_dir = os.path.join(croot, "workspaces/{proj['id']}")
out_tar = os.path.join(croot, "_cr_pull_{job_id}.tar.gz")
offset = {offset}
already = set({json.dumps(pulled)})
pull_globs = {json.dumps(pull_globs)}
want_artifacts_now = {bool(want_periodic_artifacts)}
prev_art_meta = {json.dumps(prev_art_meta)}
max_art_bytes = {max_art_bytes}

done_path = os.path.join(job_dir, "done.json")
pid_path = os.path.join(job_dir, "pid")
log_path = os.path.join(job_dir, "stdout.log")
res_dir = os.path.join(job_dir, "results")

done_obj = None
if os.path.isfile(done_path):
    with open(done_path, "r") as f:
        done_obj = json.load(f)
elif os.path.isfile(pid_path):
    try:
        pid = int(open(pid_path).read().strip())
        os.kill(pid, 0)
    except ProcessLookupError:
        done_obj = {{"exit_code": -9, "ended_ts": time.time(), "elapsed_s": 0.0, "error": "Worker process exited unexpectedly (OOM or killed)"}}
        with open(done_path, "w") as f:
            json.dump(done_obj, f)
    except Exception:
        pass
else:
    done_obj = {{"exit_code": -1, "ended_ts": time.time(), "elapsed_s": 0.0, "error": "Job directory missing on VM"}}

new_log = b""
if os.path.isfile(log_path):
    with open(log_path, "rb") as lf:
        lf.seek(offset)
        new_log = lf.read()

new_results = []
if os.path.isdir(res_dir):
    for fn in sorted(os.listdir(res_dir)):
        if (fn.endswith(".json") and not fn.endswith(".tmp")) and fn not in already:
            new_results.append(fn)

art_files = []
art_meta = {{}}
skipped_mb = 0.0
if (done_obj is not None or want_artifacts_now) and pull_globs and os.path.isdir(repo_dir):
    seen = set()
    total_b = 0
    for pat in pull_globs:
        for m in sorted(glob.glob(os.path.join(repo_dir, pat), recursive=True)):
            if os.path.isfile(m) and m not in seen:
                seen.add(m)
                rel_p = os.path.relpath(m, repo_dir)
                st = os.stat(m)
                sig = [st.st_size, int(st.st_mtime)]
                if done_obj is None and prev_art_meta.get(rel_p) == sig:
                    continue
                if total_b + st.st_size <= max_art_bytes:
                    total_b += st.st_size
                    art_files.append((m, rel_p))
                    art_meta[rel_p] = sig
                else:
                    skipped_mb += st.st_size / (1024.0 * 1024.0)

has_tar = bool(new_log or new_results or art_files)
if has_tar:
    with tarfile.open(out_tar, "w:gz") as tf:
        if new_log:
            ti = tarfile.TarInfo("log_chunk.bin")
            ti.size = len(new_log)
            tf.addfile(ti, io.BytesIO(new_log))
        for fn in new_results:
            tf.add(os.path.join(res_dir, fn), arcname=os.path.join("results", fn))
        for full_p, rel_p in art_files:
            tf.add(full_p, arcname=os.path.join("artifacts", rel_p))
elif os.path.exists(out_tar):
    try:
        os.remove(out_tar)
    except OSError:
        pass

print("CR_PROBE_JSON:" + json.dumps({{
    "done": done_obj is not None,
    "done_info": done_obj,
    "new_log_bytes": len(new_log),
    "new_results": new_results,
    "has_tar": has_tar,
    "skipped_mb": round(skipped_mb, 2),
    "art_meta": art_meta,
    "synced_artifacts": bool(done_obj is not None or want_artifacts_now),
}}))
"""
        with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False) as pf:
            pf.write(probe_code)
            probe_path = pf.name
        try:
            try:
                proc = self.run_colab(["exec", "-s", sess_name, "-f", probe_path, "--timeout", "60"], timeout=90)
            except subprocess.TimeoutExpired as te:
                msg = (
                    f"probe exec timed out after {te.timeout}s "
                    f"(stderr={_redact_snippet(te.stderr, 200)} stdout={_redact_snippet(te.stdout, 200)})"
                )
                self.log(f"[probe-timeout] {b_state['project_id']}/{b_state['name']} task {task_id} on '{sess_name}': {msg}", proj["dir"])
                return {"transient_error": msg}
        finally:
            os.unlink(probe_path)

        if proc.returncode != 0:
            err = (proc.stderr or proc.stdout).strip()
            if "lost (404/401)" in err or "not found" in err.lower():
                return {"lost": True, "error": err[:300]}
            return {"transient_error": err[:300]}

        info = None
        for line in (proc.stdout or "").splitlines():
            if line.startswith("CR_PROBE_JSON:"):
                try:
                    info = json.loads(line[len("CR_PROBE_JSON:") :])
                except (json.JSONDecodeError, ValueError) as je:
                    msg = f"Malformed CR_PROBE_JSON: {_redact_snippet(str(je), 200)}"
                    self.log(f"[probe-json-warn] {b_state['project_id']}/{b_state['name']} task {task_id}: {msg}", proj["dir"])
                    return {"transient_error": msg}
        if info is None:
            return {"transient_error": f"Missing CR_PROBE_JSON in probe output: {_redact_snippet(proc.stdout, 200)}"}

        inbox_dir = os.path.join(proj["dir"], "inbox", b_state["name"])
        os.makedirs(inbox_dir, exist_ok=True)

        if info.get("has_tar"):
            with tempfile.NamedTemporaryFile(suffix=".tar.gz", delete=False) as dtf:
                dl_tar = dtf.name
            try:
                try:
                    dl = self.run_colab(["download", "-s", sess_name, remote_pull, dl_tar], timeout=180)
                except (subprocess.TimeoutExpired, OSError) as de:
                    if isinstance(de, subprocess.TimeoutExpired):
                        msg = (
                            f"download timed out after {de.timeout}s "
                            f"(stderr={_redact_snippet(de.stderr, 200)} stdout={_redact_snippet(de.stdout, 200)})"
                        )
                    else:
                        msg = f"download OS error: {_redact_snippet(str(de), 200)}"
                    self.log(f"[probe-download-timeout] {b_state['project_id']}/{b_state['name']} task {task_id} on '{sess_name}': {msg}", proj["dir"])
                    return {"transient_error": msg}

                if dl.returncode != 0 or not os.path.isfile(dl_tar):
                    msg = f"download failed (rc={dl.returncode}): {_redact_snippet(dl.stderr or dl.stdout, 200)}"
                    self.log(f"[probe-download-warn] {b_state['project_id']}/{b_state['name']} task {task_id} on '{sess_name}': {msg}", proj["dir"])
                    return {"transient_error": msg}

                log_chunk = None
                results_buf = []
                artifacts_buf = []
                try:
                    with tarfile.open(dl_tar, "r:gz") as tf:
                        for member in tf.getmembers():
                            if member.name == "log_chunk.bin" and member.isfile():
                                fobj = tf.extractfile(member)
                                if fobj is not None:
                                    log_chunk = fobj.read()
                            elif member.name.startswith("results/") and member.isfile():
                                fn = os.path.basename(member.name)
                                fobj = tf.extractfile(member)
                                if fn and fobj is not None:
                                    results_buf.append((fn, fobj.read().decode("utf-8", errors="replace")))
                            elif member.name.startswith("artifacts/") and member.isfile():
                                rel_art = member.name[len("artifacts/") :]
                                safe_rel = os.path.normpath(rel_art).lstrip(os.sep)
                                if not safe_rel or safe_rel == "." or safe_rel.startswith(".."):
                                    continue
                                fobj = tf.extractfile(member)
                                if fobj is not None:
                                    artifacts_buf.append((safe_rel, fobj.read()))
                except (tarfile.TarError, EOFError, OSError) as te:
                    msg = f"tar extract error: {_redact_snippet(str(te), 200)}"
                    self.log(f"[probe-tar-warn] {b_state['project_id']}/{b_state['name']} task {task_id} on '{sess_name}': {msg}", proj["dir"])
                    return {"transient_error": msg}

                if log_chunk is not None:
                    log_files = [os.path.join(inbox_dir, "stdout.log")]
                    if b_state["n_tasks"] > 1:
                        log_files.append(os.path.join(inbox_dir, f"stdout_t{task_id}.log"))
                    for lf_path in log_files:
                        with open(lf_path, "ab") as out_lf:
                            out_lf.write(log_chunk)
                    tinfo["log_offset"] = offset + len(log_chunk)

                for fn, data in results_buf:
                    atomic_write(os.path.join(inbox_dir, fn), data)
                    if fn not in tinfo["pulled_results"]:
                        tinfo["pulled_results"].append(fn)

                if artifacts_buf:
                    art_root = os.path.realpath(os.path.join(inbox_dir, "artifacts"))
                    os.makedirs(art_root, exist_ok=True)
                    for safe_rel, raw_b in artifacts_buf:
                        dest = os.path.realpath(os.path.join(art_root, safe_rel))
                        if not dest.startswith(art_root + os.sep):
                            continue
                        os.makedirs(os.path.dirname(dest), exist_ok=True)
                        with open(dest, "wb") as af:
                            af.write(raw_b)

                if info.get("synced_artifacts"):
                    tinfo["last_art_sync_ts"] = time.time()
                    if info.get("art_meta"):
                        merged = dict(tinfo.get("pulled_artifacts") or {})
                        merged.update(info["art_meta"])
                        tinfo["pulled_artifacts"] = merged

                try:
                    rm_proc = self.run_colab(["rm", "-s", sess_name, remote_pull], timeout=30)
                    if rm_proc.returncode != 0:
                        self.log(
                            f"[probe-rm-warn] {b_state['project_id']}/{b_state['name']} task {task_id} on '{sess_name}': "
                            f"rm rc={rm_proc.returncode}: {_redact_snippet(rm_proc.stderr or rm_proc.stdout, 200)}",
                            proj["dir"],
                        )
                except (subprocess.TimeoutExpired, OSError) as re_err:
                    self.log(
                        f"[probe-rm-warn] {b_state['project_id']}/{b_state['name']} task {task_id} on '{sess_name}': "
                        f"rm cleanup non-fatal error: {_redact_snippet(str(re_err), 200)}",
                        proj["dir"],
                    )
            finally:
                if os.path.exists(dl_tar):
                    os.unlink(dl_tar)
        elif info.get("synced_artifacts"):
            tinfo["last_art_sync_ts"] = time.time()

        return info

    def write_batch_status(self, proj, b_state, now_ts=None):
        now_ts = now_ts or time.time()
        inbox_dir = os.path.join(proj["dir"], "inbox", b_state["name"])
        os.makedirs(inbox_dir, exist_ok=True)

        ok_cnt, err_cnt = 0, 0
        err_samples = []
        if b_state["mode"] == "configs":
            for fn in sorted(os.listdir(inbox_dir)):
                if fn.endswith(".err.json"):
                    err_cnt += 1
                    if len(err_samples) < 3:
                        try:
                            r = read_json(os.path.join(inbox_dir, fn), {})
                            err_samples.append(f"=== {fn} ===\n{r.get('error', '')[:800]}")
                        except Exception:
                            pass
                elif fn.endswith(".json"):
                    ok_cnt += 1
        else:
            t0 = b_state.get("tasks", {}).get("0", {})
            if b_state["state"] == "DONE":
                ok_cnt = 1
            elif b_state["state"] in ("FAILED", "TIMEOUT", "CANCELLED"):
                err_cnt = 1
                if t0.get("error"):
                    err_samples.append(t0["error"])

        consumed_cu = 0.0
        rate = cu_rate_for(b_state["accelerator"], b_state.get("high_mem", False))
        for tinfo in b_state.get("tasks", {}).values():
            if tinfo["state"] == "RUNNING":
                consumed_cu += max(0.0, (now_ts - tinfo["started_ts"]) / 3600.0) * rate
            else:
                consumed_cu += tinfo.get("used_cu", 0.0)

        if b_state["state"] == "QUEUED" and not b_state.get("started_ts"):
            elapsed_s = 0.0
        else:
            started_ts = b_state.get("started_ts") or b_state.get("submitted_ts", now_ts)
            end_ref = b_state.get("ended_ts") or now_ts
            elapsed_s = max(0.0, end_ref - started_ts)

        lines = [
            f"STATE={b_state['state']}",
        ]
        if b_state["state"] == "QUEUED" and b_state.get("queue_pos"):
            lines.append(f"QUEUE_POS={b_state['queue_pos']}")
        lines.extend([
            f"MODE={b_state['mode']}",
            f"PROJECT={b_state['project_id']}",
            f"BATCH={b_state['name']}",
            f"REQUESTED_ACCELERATOR={b_state.get('requested_accelerator', b_state['accelerator'])}",
            f"ACCELERATOR={b_state['accelerator']}",
            f"HIGH_MEM={1 if b_state.get('high_mem') else 0}",
            f"MOUNT_DRIVE={1 if b_state.get('mount_drive') else 0}",
            f"TASKS={b_state['n_tasks']}",
            f"OK={ok_cnt}",
            f"ERR={err_cnt}",
            f"TOTAL={b_state['n_configs']}",
            f"ELAPSED_S={elapsed_s:.1f}",
            f"BOUND_CU={b_state['bound_cu']:.3f}",
            f"USED_CU={consumed_cu:.3f}",
            f"REASON={b_state.get('reason', '')}",
            f"UPDATED={now_iso()}",
        ])
        atomic_write(os.path.join(inbox_dir, "STATUS"), "\n".join(lines) + "\n")
        if err_samples:
            atomic_write(os.path.join(inbox_dir, "FAIL_SAMPLE.txt"), "\n\n".join(err_samples) + "\n")
        return ok_cnt, err_cnt, consumed_cu

    # --- Main Poll / Admit / Reap Cycle ---
    def run_cycle(self, force_refresh=False):
        os.makedirs(self.state_dir, exist_ok=True)
        with open(self.lock_path, "w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            return self._run_cycle_locked(force_refresh=force_refresh)

    def _run_cycle_locked(self, force_refresh=False):
        now_ts = time.time()
        caps = self.load_caps()
        projects = {p["id"]: p for p in self.list_projects()}
        rstate = read_json(self.runtime_state_path, {"batches": {}})
        warm_pool = read_json(self.warm_pool_path, {})

        # Determine if there is any active, held, warm, or newly submitted outbox work
        has_new_outbox = False
        for pid, proj in projects.items():
            outbox = os.path.join(proj["dir"], "outbox")
            if os.path.isdir(outbox):
                for bf in glob.glob(os.path.join(outbox, "*.batch")):
                    bname = os.path.basename(bf)[: -len(".batch")]
                    if f"{pid}/{bname}" not in rstate["batches"]:
                        has_new_outbox = True
                        break
                if glob.glob(os.path.join(outbox, "*.cancel")):
                    has_new_outbox = True

        has_live_work = (
            force_refresh
            or has_new_outbox
            or bool(warm_pool)
            or any(
                b["state"] in ("RUNNING", "QUEUED") or b["state"].startswith("HELD_")
                for b in rstate["batches"].values()
            )
        )
        # In test mode (custom COLAB_BIN), always fetch fresh mock state directly.
        if os.environ.get("COLAB_BIN"):
            has_live_work = True

        live_usage, live_sessions, sess_err = self.get_api_snapshot(has_live_work, caps, now_ts)
        vms_mutated = False

        # 1. Poll running batches & handle cancellations / walltime timeouts
        for b_key, b_state in list(rstate["batches"].items()):
            proj = projects.get(b_state["project_id"])
            if not proj:
                continue
            cancel_file = os.path.join(proj["dir"], "outbox", f"{b_state['name']}.cancel")
            is_cancelled = os.path.isfile(cancel_file)

            if (b_state["state"].startswith("HELD_") or b_state["state"] == "QUEUED") and is_cancelled:
                prev_st = b_state["state"]
                for tinfo in b_state.get("tasks", {}).values():
                    if tinfo["state"] == "PENDING":
                        tinfo["state"] = "CANCELLED"
                b_state["state"] = "CANCELLED"
                b_state["ended_ts"] = now_ts
                b_state["queue_pos"] = None
                b_state["reason"] = "Cancelled while queued" if prev_st == "QUEUED" else "Cancelled while held"
                os.unlink(cancel_file)
                ok_cnt, _, used_cu = self.write_batch_status(proj, b_state, now_ts)
                self.append_event(proj["id"], proj["dir"], b_state["name"], "CANCELLED", ok_cnt, b_state["n_configs"], used_cu)
                continue

            if b_state["state"] != "RUNNING":
                continue

            rate = cu_rate_for(b_state["accelerator"], b_state.get("high_mem", False))
            for t_str, tinfo in list(b_state.get("tasks", {}).items()):
                if tinfo["state"] != "RUNNING":
                    continue
                task_id = int(t_str)
                sess = tinfo["session"]
                elapsed_task = now_ts - tinfo["started_ts"]

                if is_cancelled or elapsed_task > b_state["walltime_sec"]:
                    final_st = "CANCELLED" if is_cancelled else "TIMEOUT"
                    self.probe_and_pull_task(proj, b_state, task_id, tinfo, caps, force_pull_artifacts=True)
                    self.stop_vm(sess, reason=f"{b_key} {final_st}")
                    vms_mutated = True
                    tinfo["state"] = final_st
                    tinfo["ended_ts"] = now_ts
                    tinfo["used_cu"] = max(0.0, elapsed_task / 3600.0) * rate
                    tinfo["error"] = f"Task terminated due to {final_st} after {elapsed_task:.1f}s"
                    continue

                res = self.probe_and_pull_task(proj, b_state, task_id, tinfo, caps)
                if res.get("lost"):
                    vms_mutated = True
                    tinfo["state"] = "FAILED"
                    tinfo["ended_ts"] = now_ts
                    tinfo["used_cu"] = max(0.0, elapsed_task / 3600.0) * rate
                    tinfo["error"] = f"Colab session lost: {res.get('error', '')}"
                elif res.get("done"):
                    done_info = res.get("done_info") or {}
                    ec = int(done_info.get("exit_code", 1))
                    tinfo["state"] = "DONE" if ec == 0 else "FAILED"
                    tinfo["exit_code"] = ec
                    tinfo["ended_ts"] = now_ts
                    tinfo["used_cu"] = max(0.0, elapsed_task / 3600.0) * rate
                    if ec != 0:
                        tinfo["error"] = done_info.get("error") or f"Exited with code {ec}"

                    keep_ttl = min(b_state.get("keep_warm_sec", 0), caps["MAX_IDLE_TTL_SEC"])
                    if keep_ttl > 0:
                        warm_pool[sess] = {
                            "project_id": proj["id"],
                            "accelerator": b_state["accelerator"],
                            "high_mem": b_state.get("high_mem", False),
                            "drive_mounted": tinfo.get("drive_mounted", False),
                            "idle_since_ts": now_ts,
                            "expires_at_ts": now_ts + keep_ttl,
                        }
                        self.log(f"Parked VM '{sess}' in warm pool for {keep_ttl}s", proj["dir"])
                    else:
                        self.stop_vm(sess, reason=f"{b_key} task {task_id} complete")
                        vms_mutated = True

            if is_cancelled:
                for tinfo in b_state.get("tasks", {}).values():
                    if tinfo["state"] == "PENDING":
                        tinfo["state"] = "CANCELLED"
                if os.path.exists(cancel_file):
                    os.unlink(cancel_file)

            t_states = [t["state"] for t in b_state.get("tasks", {}).values()]
            if all(s in ("DONE", "FAILED", "TIMEOUT", "CANCELLED") for s in t_states):
                if any(s == "CANCELLED" for s in t_states):
                    b_state["state"] = "CANCELLED"
                elif any(s == "TIMEOUT" for s in t_states):
                    b_state["state"] = "TIMEOUT"
                elif any(s == "FAILED" for s in t_states):
                    b_state["state"] = "FAILED"
                else:
                    b_state["state"] = "DONE"
                b_state["ended_ts"] = now_ts
                b_state["reason"] = ""
                ok_cnt, _, used_cu = self.write_batch_status(proj, b_state, now_ts)
                self.record_ledger(
                    proj["id"],
                    b_state["name"],
                    b_state["submitted_ts"],
                    now_ts,
                    b_state["accelerator"],
                    b_state["bound_cu"],
                    used_cu,
                    b_state["state"],
                )
                self.append_event(proj["id"], proj["dir"], b_state["name"], b_state["state"], ok_cnt, b_state["n_configs"], used_cu)
                self.log(f"Batch {b_key} finished: {b_state['state']} (ok={ok_cnt}/{b_state['n_configs']}, used_cu={used_cu:.3f})", proj["dir"])
            else:
                self.write_batch_status(proj, b_state, now_ts)

        # 2. Discover new outbox/<name>.batch files in chronological mtime order across projects
        new_batch_files = []
        for pid, proj in projects.items():
            outbox = os.path.join(proj["dir"], "outbox")
            if not os.path.isdir(outbox):
                continue
            for bf in glob.glob(os.path.join(outbox, "*.batch")):
                bname = os.path.basename(bf)[: -len(".batch")]
                if f"{pid}/{bname}" in rstate["batches"]:
                    continue
                try:
                    mtime = os.path.getmtime(bf)
                except OSError:
                    mtime = now_ts
                new_batch_files.append((mtime, pid, bname, proj, bf))
        new_batch_files.sort(key=lambda item: (item[0], item[1], item[2]))

        for disc_idx, (_, pid, bname, proj, _) in enumerate(new_batch_files):
            b_key = f"{pid}/{bname}"
            disc_ts = now_ts + disc_idx * 1e-3
            try:
                meta = self.parse_batch_descriptor(proj, bname, caps)
                meta["state"] = "HELD_CAP"
                meta["submitted_ts"] = disc_ts
                meta["reason"] = "Queued for admission"
                meta["tasks"] = {
                    str(t): {
                        "state": "PENDING",
                        "log_offset": 0,
                        "pulled_results": [],
                        "launch_attempts": 0,
                        "next_retry_ts": 0.0,
                    }
                    for t in range(meta["n_tasks"])
                }
                rstate["batches"][b_key] = meta
                self.write_batch_status(proj, meta, now_ts)
                fb_desc = ",".join(
                    f"{c['accelerator']}{':hm' if c.get('high_mem') else ''}" for c in meta.get("candidates", [])[1:]
                )
                fb_note = f", fallback=[{fb_desc}]" if fb_desc else ""
                self.log(
                    f"Discovered batch {b_key} ({meta['mode']}, {meta['accelerator']}{fb_note}, "
                    f"mount_drive={meta['mount_drive']}, bound={meta['bound_cu']:.2f} CU)",
                    proj["dir"],
                )
                if meta.get("dropped_fallbacks"):
                    self.log(
                        f"[gpu-fallback] {b_key}: dropped higher-tier fallback(s) "
                        f"[{', '.join(meta['dropped_fallbacks'])}] "
                        f"(ALLOW_HIGHER_TIER_FALLBACK=0; sticking to <= {meta['requested_accelerator']})",
                        proj["dir"],
                    )
            except Exception as e:
                bad_meta = {
                    "project_id": pid,
                    "name": bname,
                    "mode": "configs",
                    "state": "FAILED",
                    "requested_accelerator": "CPU",
                    "accelerator": "CPU",
                    "n_tasks": 0,
                    "n_configs": 0,
                    "bound_cu": 0.0,
                    "submitted_ts": disc_ts,
                    "ended_ts": now_ts,
                    "reason": f"Invalid descriptor: {e}",
                    "tasks": {},
                }
                rstate["batches"][b_key] = bad_meta
                self.write_batch_status(proj, bad_meta, now_ts)
                self.log(f"Rejected malformed batch {b_key}: {e}", proj["dir"])

        # Count external sessions from current snapshot before launching
        ext_sessions_now = sum(1 for s in (live_sessions or []) if not s["name"].startswith("cr_"))

        # 3. Admit HELD_CAP batches into QUEUED & launch PENDING tasks FIFO up to VM concurrency limits
        day_hist, month_hist = self.ledger_totals(now_ts)
        slot_limit_hit_at = None
        for b_key, b_state in sorted(rstate["batches"].items(), key=lambda kv: kv[1].get("submitted_ts", 0)):
            proj = projects.get(b_state["project_id"])
            if not proj:
                continue

            if b_state["state"] == "HELD_CAP":
                act_cons, act_res, _ = self.compute_active_usage(rstate, now_ts, exclude_batch_key=b_key)
                candidates = b_state.get("candidates") or [
                    {"accelerator": b_state["accelerator"], "hw_kind": b_state.get("hw_kind", "GPU"), "high_mem": b_state.get("high_mem", False)}
                ]
                admitted_cand = None
                first_reason = ""
                req_acc = b_state.get("requested_accelerator", b_state["accelerator"])
                req_hm = bool(b_state.get("requested_high_mem", b_state.get("high_mem", False)))
                req_rate = cu_rate_for(req_acc, req_hm)
                allow_higher = bool(caps.get("ALLOW_HIGHER_TIER_FALLBACK", False))
                for idx, cand in enumerate(candidates):
                    c_acc, c_hm = cand["accelerator"], bool(cand.get("high_mem", False))
                    if not allow_higher and (c_acc, c_hm) != (req_acc, req_hm) and cu_rate_for(c_acc, c_hm) > req_rate:
                        if idx == 0:
                            first_reason = f"{c_acc} blocked: higher tier than {req_acc} (ALLOW_HIGHER_TIER_FALLBACK=0)"
                        continue
                    ok_cap, c_bound, reason = self.check_spec_against_caps(
                        cand["accelerator"],
                        cand.get("high_mem", False),
                        b_state["n_tasks"],
                        b_state["walltime_sec"],
                        caps,
                        day_hist,
                        month_hist,
                        act_cons,
                        act_res,
                        live_usage,
                    )
                    if ok_cap:
                        admitted_cand = (cand, c_bound)
                        break
                    if idx == 0:
                        first_reason = reason

                if admitted_cand is None:
                    b_state["reason"] = first_reason or "No candidate accelerator fits current caps"
                    self.write_batch_status(proj, b_state, now_ts)
                    continue

                cand0, bound0 = admitted_cand
                b_state["accelerator"] = cand0["accelerator"]
                b_state["hw_kind"] = cand0["hw_kind"]
                b_state["high_mem"] = bool(cand0.get("high_mem", False))
                b_state["bound_cu"] = bound0
                b_state["state"] = "QUEUED"
                b_state["reason"] = "Queued for available VM slot"

            if b_state["state"] in ("QUEUED", "RUNNING"):
                act_cons_other, act_res_other, _ = self.compute_active_usage(rstate, now_ts, exclude_batch_key=b_key)
                _, _, active_vms = self.compute_active_usage(rstate, now_ts)
                batch_running = sum(1 for t in b_state["tasks"].values() if t["state"] == "RUNNING")
                live_total_now = (
                    max(active_vms + ext_sessions_now, len(live_sessions))
                    if live_sessions is not None
                    else (active_vms + ext_sessions_now)
                )

                for t_str, tinfo in sorted(b_state["tasks"].items(), key=lambda kv: int(kv[0])):
                    if tinfo["state"] != "PENDING":
                        continue
                    if active_vms >= caps["MAX_CONCURRENT_VMS"] or batch_running >= b_state["throttle"]:
                        if batch_running == 0:
                            b_state["state"] = "QUEUED"
                            b_state["reason"] = (
                                f"Queued (waiting for active VM slot; {active_vms}/{caps['MAX_CONCURRENT_VMS']} in use)"
                            )
                        break

                    # Slot-aware HTTP 412 wait: do not hammer Google or burn launch_attempts until a live session ends
                    if slot_limit_hit_at is not None and live_total_now >= slot_limit_hit_at:
                        tinfo["wait_for_session_drop_from"] = slot_limit_hit_at
                        tinfo["next_retry_ts"] = 0.0
                        if batch_running == 0:
                            b_state["state"] = "QUEUED"
                        b_state["reason"] = (
                            f"Queued (waiting for {live_total_now} active Colab session(s) to finish; HTTP 412 slot limit)"
                        )
                        break

                    wait_drop = int(tinfo.get("wait_for_session_drop_from") or 0)
                    if wait_drop > 0:
                        if live_total_now >= wait_drop:
                            if batch_running == 0:
                                b_state["state"] = "QUEUED"
                            b_state["reason"] = (
                                f"Queued (waiting for {live_total_now} active Colab session(s) to finish; HTTP 412 slot limit)"
                            )
                            break
                        tinfo["wait_for_session_drop_from"] = 0

                    # Fix #3: Honor exponential retry backoff timer without hammering /tun/m/assign!
                    next_retry = float(tinfo.get("next_retry_ts", 0.0))
                    if now_ts < next_retry:
                        wait_left = int(max(1, round(next_retry - now_ts)))
                        prev_msg = tinfo.get("last_launch_error", "Allocation backoff")
                        if batch_running == 0:
                            b_state["state"] = "QUEUED"
                        b_state["reason"] = f"{prev_msg} (next retry in {wait_left}s)"
                        continue

                    task_id = int(t_str)
                    sess_name = None
                    try:
                        sess_name, was_mounted, _ = self.acquire_vm(
                            proj,
                            b_state,
                            warm_pool,
                            live_sessions,
                            caps,
                            day_hist,
                            month_hist,
                            act_cons_other,
                            act_res_other,
                            live_usage,
                        )
                        vms_mutated = True
                        drive_mounted = was_mounted
                        if b_state.get("mount_drive"):
                            ok_drv, drv_msg = self.ensure_drive_mounted(sess_name, was_mounted)
                            if not ok_drv:
                                self.stop_vm(sess_name, reason="Headless Drive mount unsupported on fresh VM (dfs_ephemeral)")
                                b_state["state"] = "HELD_DRIVE_AUTH"
                                b_state["queue_pos"] = None
                                b_state["reason"] = (
                                    "Colab dfs_ephemeral requires browser UI consent per fresh VM; "
                                    "resubmit with mount_drive=False + pull_globs + secrets.env. " + drv_msg[:140]
                                )
                                self.write_batch_status(proj, b_state, now_ts)
                                break
                            drive_mounted = True
                        self.launch_task_on_vm(proj, b_state, task_id, sess_name, caps)
                        tinfo["state"] = "RUNNING"
                        tinfo["session"] = sess_name
                        tinfo["drive_mounted"] = drive_mounted
                        tinfo["started_ts"] = time.time()
                        tinfo["next_retry_ts"] = 0.0
                        tinfo["wait_for_session_drop_from"] = 0
                        tinfo["last_launch_error"] = ""
                        b_state["state"] = "RUNNING"
                        b_state["started_ts"] = b_state.get("started_ts") or tinfo["started_ts"]
                        b_state["queue_pos"] = None
                        b_state["reason"] = ""
                        active_vms += 1
                        batch_running += 1
                        live_total_now = max(live_total_now + 1, active_vms + ext_sessions_now)
                        self.log(
                            f"Launched {b_key} task {task_id} on VM '{sess_name}' ({b_state['accelerator']}, high_mem={b_state.get('high_mem', False)})",
                            proj["dir"],
                        )
                    except AllocationFailure as af:
                        vms_mutated = True
                        if af.kind == "RATE_LIMITED":
                            b_state["state"] = "HELD_RATE_LIMIT"
                            b_state["queue_pos"] = None
                            b_state["reason"] = f"{af.detail} — automatic retries halted to protect account."
                            self.log(f"[circuit-breaker] {b_key} paused: {b_state['reason']}", proj["dir"])
                            break

                        if af.kind == "HTTP_412":
                            cur_live = live_total_now
                            if cur_live == 0:
                                refreshed_sess, _ = self.fetch_live_sessions()
                                if refreshed_sess is not None:
                                    live_sessions = refreshed_sess
                                    ext_sessions_now = sum(1 for s in live_sessions if not s["name"].startswith("cr_"))
                                    cur_live = max(active_vms + ext_sessions_now, len(live_sessions))
                                    live_total_now = cur_live
                            if cur_live > 0:
                                tinfo["wait_for_session_drop_from"] = cur_live
                                tinfo["next_retry_ts"] = 0.0
                                tinfo["last_launch_error"] = ""
                                slot_limit_hit_at = cur_live
                                if batch_running == 0:
                                    b_state["state"] = "QUEUED"
                                b_state["reason"] = (
                                    f"Queued (waiting for {cur_live} active Colab session(s) to finish; HTTP 412 slot limit)"
                                )
                                self.log(f"[slot-wait] {b_key} task {task_id}: {b_state['reason']}", proj["dir"])
                                break

                        attempts = int(tinfo.get("launch_attempts", 0)) + 1
                        tinfo["launch_attempts"] = attempts
                        max_att = caps["MAX_LAUNCH_ATTEMPTS"]
                        if max_att > 0 and attempts >= max_att:
                            b_state["state"] = "HELD_CAPACITY"
                            b_state["queue_pos"] = None
                            b_state["reason"] = f"Paused after {attempts} spaced allocation attempts ({af.detail}). Cancel or resubmit later."
                            self.log(f"[backoff-cap] {b_key} moved to HELD_CAPACITY after {attempts} attempts: {af.detail}", proj["dir"])
                            break

                        delay = min(300, 30 * (2 ** min(attempts - 1, 4)))
                        tinfo["next_retry_ts"] = time.time() + delay
                        base_msg = f"Allocation deferred: {af.detail} (attempt {attempts}/{max_att})"
                        tinfo["last_launch_error"] = base_msg
                        if batch_running == 0:
                            b_state["state"] = "QUEUED"
                        b_state["reason"] = f"{base_msg} (next retry in {delay}s)"
                        self.log(f"{b_key} task {task_id}: {b_state['reason']}", proj["dir"])
                        break
                    except Exception as e:
                        vms_mutated = True
                        if sess_name:
                            self.stop_vm(sess_name, reason="Launch failure cleanup")
                        attempts = int(tinfo.get("launch_attempts", 0)) + 1
                        tinfo["launch_attempts"] = attempts
                        delay = min(300, 30 * (2 ** min(attempts - 1, 4)))
                        tinfo["next_retry_ts"] = time.time() + delay
                        base_msg = f"VM launch error (attempt {attempts}): {str(e)[:200]}"
                        tinfo["last_launch_error"] = base_msg
                        if batch_running == 0:
                            b_state["state"] = "QUEUED"
                        b_state["reason"] = f"{base_msg} (next retry in {delay}s)"
                        self.log(f"Failed launching {b_key} task {task_id}: {e} (backoff {delay}s)", proj["dir"])
                        break
                self.write_batch_status(proj, b_state, now_ts)

        # Assign 1-based FIFO queue positions to all QUEUED batches and refresh their STATUS files
        q_pos = 0
        for b_key, b_state in sorted(rstate["batches"].items(), key=lambda kv: kv[1].get("submitted_ts", 0)):
            proj = projects.get(b_state["project_id"])
            if b_state["state"] == "QUEUED":
                q_pos += 1
                b_state["queue_pos"] = q_pos
                if proj:
                    self.write_batch_status(proj, b_state, now_ts)
            elif b_state.get("queue_pos") is not None:
                b_state["queue_pos"] = None

        # 4. Expire idle warm-pool VMs past TTL
        now_end = time.time()
        for sess_name, w in list(warm_pool.items()):
            if now_end >= w.get("expires_at_ts", 0):
                self.stop_vm(sess_name, reason="Warm-pool idle TTL expired")
                warm_pool.pop(sess_name, None)
                vms_mutated = True

        # 5. Orphan Reaper: re-fetch sessions only if VMs were started/stopped this cycle
        active_sessions = {
            t["session"]
            for b in rstate["batches"].values()
            if b["state"] == "RUNNING"
            for t in b.get("tasks", {}).values()
            if t["state"] == "RUNNING" and t.get("session")
        }
        if vms_mutated:
            live_sessions_after, sess_err = self.fetch_live_sessions()
            live_usage = self.fetch_live_usage()
            atomic_write_json(
                self.api_cache_path,
                {"ts": time.time(), "live_usage": live_usage, "live_sessions": live_sessions_after, "sess_err": sess_err},
            )
        else:
            live_sessions_after = live_sessions

        external_sessions = 0
        if live_sessions_after is not None:
            live_names = {s["name"] for s in live_sessions_after}
            for w_sess in list(warm_pool.keys()):
                if w_sess not in live_names:
                    warm_pool.pop(w_sess, None)
            for s in live_sessions_after:
                sname = s["name"]
                if sname.startswith("cr_"):
                    if sname == "cr_auth_check":
                        continue
                    if sname not in active_sessions and sname not in warm_pool:
                        self.log(f"[orphan-reaper] Stopping orphan relay session '{sname}' ({s['endpoint']})")
                        self.stop_vm(sname, reason="orphan-reaper")
                else:
                    external_sessions += 1

        # 6. Persist state & write LOAD + heartbeat into global state and all linked projects
        atomic_write_json(self.runtime_state_path, rstate)
        atomic_write_json(self.warm_pool_path, warm_pool)

        act_cons, act_res, active_vms = self.compute_active_usage(rstate, now_end)
        day_hist, month_hist = self.ledger_totals(now_end)
        bal_str = f"{live_usage['balance']:.2f}" if live_usage.get("balance") is not None else "UNKNOWN"
        rate_str = f"{live_usage['rate_hr']:.2f}" if live_usage.get("rate_hr") is not None else "UNKNOWN"
        held_cnt = sum(1 for b in rstate["batches"].values() if b["state"].startswith("HELD_"))
        queued_cnt = sum(1 for b in rstate["batches"].values() if b["state"] == "QUEUED")
        egpus_str = ",".join(live_usage.get("eligible_gpus") or []) or "UNKNOWN"
        etpus_str = ",".join(live_usage.get("eligible_tpus") or []) or "UNKNOWN"
        loaded_secrets = sorted(self.load_secrets(caps).keys())
        warm_drive_cnt = sum(1 for w in warm_pool.values() if w.get("drive_mounted"))

        load_lines = [
            f"UPDATED={now_iso()}",
            f"AUTH_OK={1 if live_usage.get('ok') else 0}",
            f"ACCOUNT_BALANCE_CU={bal_str}",
            f"ACCOUNT_BURN_RATE_CU_HR={rate_str}",
            f"MIN_ACCOUNT_CU_RESERVE={caps['MIN_ACCOUNT_CU_RESERVE']:.1f}",
            f"RELAY_DAY_CONSUMED_CU={day_hist + act_cons:.2f}",
            f"RELAY_30D_CONSUMED_CU={month_hist + act_cons:.2f}",
            f"RELAY_RESERVED_CU={act_res:.2f}",
            f"MAX_DAY_CU={caps['MAX_DAY_CU']:.1f}",
            f"MAX_ROLLING_30D_CU={caps['MAX_ROLLING_30D_CU']:.1f}",
            f"MAX_BATCH_CU={caps['MAX_BATCH_CU']:.1f}",
            f"ACTIVE_RELAY_VMS={active_vms}",
            f"WARM_POOL_VMS={len(warm_pool)}",
            f"EXTERNAL_COLAB_SESSIONS={external_sessions}",
            f"MAX_CONCURRENT_VMS={caps['MAX_CONCURRENT_VMS']}",
            f"QUEUED_BATCHES={queued_cnt}",
            f"HELD_BATCHES={held_cnt}",
            f"ALLOWED_ACCELERATORS={','.join(sorted(caps['ALLOWED_ACCELERATORS']))}",
            f"ALLOW_HIGHER_TIER_FALLBACK={1 if caps.get('ALLOW_HIGHER_TIER_FALLBACK') else 0}",
            f"ELIGIBLE_GPUS={egpus_str}",
            f"ELIGIBLE_TPUS={etpus_str}",
            f"DRIVE_AUTH_OK={1 if warm_drive_cnt > 0 else 0}",
            "DRIVE_MOUNT_MODE=per_vm_interactive_dfs_ephemeral",
            f"ALLOC_MODE={'public_api' if caps.get('PUBLIC_API_PROJECT') else 'tunnel'}",
            f"SECRETS_LOADED={','.join(loaded_secrets) if loaded_secrets else 'NONE'}",
        ]
        if not live_usage.get("ok"):
            clean_aerr = " ".join((live_usage.get("error") or "").split())[:240]
            load_lines.append(f"AUTH_ERROR={clean_aerr}")
        if sess_err:
            clean_serr = " ".join(sess_err.split())[:240]
            load_lines.append(f"SESSIONS_ERROR={clean_serr}")
        load_text = "\n".join(load_lines) + "\n"
        hb_text = f"{int(now_end)} {now_iso()}\n"

        atomic_write(self.load_path, load_text)
        atomic_write(self.heartbeat_path, hb_text)
        for proj in projects.values():
            p_state = os.path.join(proj["dir"], "state")
            os.makedirs(p_state, exist_ok=True)
            atomic_write(os.path.join(p_state, "LOAD"), load_text)
            atomic_write(os.path.join(p_state, "heartbeat"), hb_text)

        return {
            "active_vms": active_vms,
            "warm_vms": len(warm_pool),
            "queued_batches": queued_cnt,
            "held_batches": held_cnt,
            "live_usage": live_usage,
        }

    # --- Daemon & Helper Commands ---
    def daemon_pid(self):
        if not os.path.isfile(self.pid_path):
            return None
        try:
            pid = int(open(self.pid_path, "r", encoding="utf-8").read().strip())
            os.kill(pid, 0)
            return pid
        except Exception:
            return None

    def wake_daemon(self):
        pid = self.daemon_pid()
        if pid:
            try:
                os.kill(pid, signal.SIGUSR1)
                return True
            except Exception:
                return False
        return False

    def run_daemon_loop(self):
        existing = self.daemon_pid()
        if existing and existing != os.getpid():
            print(f"colab-relay daemon already running (PID {existing})", file=sys.stderr)
            sys.exit(1)
        atomic_write(self.pid_path, f"{os.getpid()}\n")
        stop_flag = {"stop": False, "signal": None}
        woke = {"woke": False}

        def on_term(signum, frame):
            stop_flag["stop"] = True
            stop_flag["signal"] = signum

        def on_usr1(signum, frame):
            woke["woke"] = True

        signal.signal(signal.SIGINT, on_term)
        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGUSR1, on_usr1)

        def _stop_caff(proc):
            if proc is None:
                return
            try:
                proc.terminate()
                proc.wait(timeout=5)
            except Exception:
                try:
                    proc.kill()
                except Exception:
                    pass

        caff_proc = None
        self.log(f"colab-relay daemon started (PID {os.getpid()})")
        try:
            first_iter = True
            while not stop_flag["stop"]:
                force_ref = first_iter or woke["woke"]
                first_iter = False
                woke["woke"] = False
                try:
                    summary = self.run_cycle(force_refresh=force_ref)
                    need_awake = (
                        (summary["active_vms"] > 0)
                        or (summary["warm_vms"] > 0)
                        or (summary.get("queued_batches", 0) > 0)
                        or (summary["held_batches"] > 0)
                    )
                    if need_awake and caff_proc is None and shutil.which("caffeinate"):
                        caff_proc = subprocess.Popen(["caffeinate", "-i"], stdin=subprocess.DEVNULL)
                    elif not need_awake and caff_proc is not None:
                        _stop_caff(caff_proc)
                        caff_proc = None
                except Exception:
                    tb_red = _redact_snippet(traceback.format_exc(), 2000)
                    try:
                        self.log(f"[daemon-error] Unhandled exception in run_cycle (continuing loop): {tb_red}")
                    except Exception:
                        pass

                try:
                    poll_sec = int(self.load_caps()["POLL_SEC"])
                except Exception:
                    poll_sec = 30
                for _ in range(max(1, poll_sec * 2)):
                    if stop_flag["stop"] or woke["woke"]:
                        break
                    time.sleep(0.5)
        finally:
            _stop_caff(caff_proc)
            if os.path.isfile(self.pid_path):
                try:
                    os.unlink(self.pid_path)
                except OSError:
                    pass
            sig = stop_flag["signal"]
            if sig is not None:
                try:
                    sig_name = signal.Signals(sig).name
                except Exception:
                    sig_name = str(sig)
                self.log(f"colab-relay daemon stopped (signal={sig_name})")
            else:
                self.log("colab-relay daemon stopped (unexpected exit)")

    def start_daemon(self):
        pid = self.daemon_pid()
        if pid:
            return {"already_running": True, "pid": pid}
        tmux_bin = shutil.which("tmux") or ("/opt/homebrew/bin/tmux" if os.path.isfile("/opt/homebrew/bin/tmux") else None)
        tmux_sock = os.environ.get("COLAB_RELAY_TMUX_SOCKET", "default")
        tmux_sess = "colab-relay"
        launch_argv = (
            [sys.executable, "-m", "colab_relay.relay", "run"]
            if __package__
            else [sys.executable, os.path.abspath(__file__), "run"]
        )
        stderr_log = os.path.join(self.state_dir, "daemon_stderr.log")
        if tmux_bin:
            has = subprocess.run(
                [tmux_bin, "-L", tmux_sock, "has-session", "-t", "=" + tmux_sess],
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
            cmd_str = "exec " + " ".join(f"'{a}'" for a in launch_argv) + f" >>'{stderr_log}' 2>&1"
            place = (
                ["new-window", "-d", "-t", tmux_sess + ":", "-n", "relay", "-c", self.home, cmd_str]
                if has.returncode == 0
                else ["new-session", "-d", "-s", tmux_sess, "-n", "relay", "-c", self.home, cmd_str]
            )
            r = subprocess.run([tmux_bin, "-L", tmux_sock] + place, stdin=subprocess.DEVNULL, capture_output=True, text=True)
            if r.returncode == 0:
                for _ in range(25):
                    if self.daemon_pid():
                        return {"already_running": False, "pid": self.daemon_pid(), "launcher": "tmux"}
                    time.sleep(0.1)

        log_f = open(self.log_path, "a", encoding="utf-8")
        proc = subprocess.Popen(
            launch_argv,
            cwd=self.home,
            stdin=subprocess.DEVNULL,
            stdout=log_f,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        log_f.close()
        for _ in range(20):
            if self.daemon_pid():
                break
            time.sleep(0.1)
        return {"already_running": False, "pid": self.daemon_pid() or proc.pid, "launcher": "detached"}

    def stop_daemon(self, stop_vms=False):
        pid = self.daemon_pid()
        if pid:
            os.kill(pid, signal.SIGTERM)
            for _ in range(30):
                if not self.daemon_pid():
                    break
                time.sleep(0.1)
        if stop_vms:
            self.stop_all_relay_vms()
        return {"stopped_pid": pid}

    def retry_batch(self, batch_name, project_id=None):
        with open(self.lock_path, "w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            rstate = read_json(self.runtime_state_path, {"batches": {}})
            matched = []
            for b_key, b in rstate.get("batches", {}).items():
                if b["name"] != batch_name:
                    continue
                if project_id and b["project_id"] != project_id:
                    continue
                if b["state"] in ("HELD_CAPACITY", "HELD_RATE_LIMIT", "HELD_DRIVE_AUTH", "HELD_CAP", "QUEUED", "RUNNING"):
                    if b["state"] not in ("RUNNING", "QUEUED"):
                        b["state"] = "HELD_CAP"
                    b["reason"] = "Manual retry requested"
                    for tinfo in b.get("tasks", {}).values():
                        if tinfo["state"] == "PENDING":
                            tinfo["launch_attempts"] = 0
                            tinfo["next_retry_ts"] = 0.0
                            tinfo["wait_for_session_drop_from"] = 0
                            tinfo["last_launch_error"] = ""
                    matched.append(b_key)
            atomic_write_json(self.runtime_state_path, rstate)
        self.wake_daemon()
        return matched

    def stop_warm(self, project_id=None):
        with open(self.lock_path, "w", encoding="utf-8") as lock_f:
            fcntl.flock(lock_f, fcntl.LOCK_EX)
            warm_pool = read_json(self.warm_pool_path, {})
            stopped = []
            for sess, w in list(warm_pool.items()):
                if project_id and w.get("project_id") != project_id:
                    continue
                self.stop_vm(sess, reason="manual stop-warm")
                warm_pool.pop(sess, None)
                stopped.append(sess)
            atomic_write_json(self.warm_pool_path, warm_pool)
        return stopped

    def stop_all_relay_vms(self):
        sessions, _ = self.fetch_live_sessions()
        stopped = []
        for s in sessions or []:
            if s["name"].startswith("cr_"):
                self.stop_vm(s["name"], reason="stop-all")
                stopped.append(s["name"])
        atomic_write_json(self.warm_pool_path, {})
        return stopped

    def status_dict(self, refresh=False, include_old=False, max_age_days=7, limit=10):
        if refresh or not os.path.isfile(self.load_path):
            self.run_cycle(force_refresh=True)
        load_kv = parse_kv_file(self.load_path)
        rstate = read_json(self.runtime_state_path, {"batches": {}})
        warm_pool = read_json(self.warm_pool_path, {})
        pid = self.daemon_pid()
        now_ts = time.time()

        def _serialize_batch(b, is_terminal):
            ref_ts = b.get("ended_ts") or b.get("submitted_ts") or now_ts
            age_h = round(max(0.0, (now_ts - float(ref_ts)) / 3600.0), 2)
            out = {
                "project_id": b["project_id"],
                "name": b["name"],
                "mode": b.get("mode", "configs"),
                "state": b["state"],
                "requested_accelerator": b.get("requested_accelerator", b.get("accelerator")),
                "accelerator": b.get("accelerator"),
                "bound_cu": round(b.get("bound_cu", 0.0), 3),
                "reason": b.get("reason", ""),
                "submitted_at": iso_from_ts(b.get("submitted_ts")),
                "ended_at": iso_from_ts(b.get("ended_ts")),
                "age_hours": age_h,
                "stale": bool(is_terminal and age_h >= 24.0),
            }
            if b.get("state") == "QUEUED" and b.get("queue_pos"):
                out["queue_position"] = int(b["queue_pos"])
            return out

        active_raw = []
        terminal_raw = []
        for b in rstate.get("batches", {}).values():
            if b.get("state") in ("RUNNING", "QUEUED") or str(b.get("state", "")).startswith("HELD_"):
                active_raw.append(b)
            else:
                terminal_raw.append(b)

        def _active_sort_key(b):
            st = b.get("state", "")
            rank = 0 if st == "RUNNING" else (1 if st == "QUEUED" else 2)
            return (rank, b.get("submitted_ts", 0))

        active_raw.sort(key=_active_sort_key)
        terminal_raw.sort(key=lambda b: b.get("ended_ts") or b.get("submitted_ts") or 0, reverse=True)

        active_batches = [_serialize_batch(b, False) for b in active_raw]
        terminal_serialized = [_serialize_batch(b, True) for b in terminal_raw]

        if include_old:
            filtered_terminal = terminal_serialized
        else:
            max_age_h = float(max_age_days) * 24.0
            filtered_terminal = [b for b in terminal_serialized if b["age_hours"] <= max_age_h]

        recent_batches = filtered_terminal[: max(1, int(limit))] if not include_old else filtered_terminal
        omitted_old_batches = len(terminal_serialized) - len(recent_batches)

        return {
            "daemon_running": pid is not None,
            "daemon_pid": pid,
            "relay_home": self.home,
            "load": load_kv,
            "warm_pool": warm_pool,
            "projects": [
                {
                    "id": p["id"],
                    "root": p["root"],
                    "relay_dir": p["dir"],
                    "default_gpu": p["default_gpu"] or "L4",
                    "mount_drive": p["mount_drive"],
                }
                for p in self.list_projects()
            ],
            "active_batches": active_batches,
            "recent_batches": recent_batches,
            "omitted_old_batches": omitted_old_batches,
        }


def main():
    parser = argparse.ArgumentParser(description="colab-relay host controller")
    sub = parser.add_subparsers(dest="cmd")

    sub.add_parser("run", help="Run foreground daemon loop")
    sub.add_parser("start-daemon", help="Start background daemon")
    p_stop = sub.add_parser("stop-daemon", help="Stop background daemon")
    p_stop.add_argument("--stop-vms", action="store_true")

    sub.add_parser("once", help="Run a single poll/admit/reap cycle")
    p_st = sub.add_parser("status", help="Show relay status")
    p_st.add_argument("--json", action="store_true")
    p_st.add_argument("--refresh", action="store_true")

    sub.add_parser("init", help="Initialize COLAB_RELAY_HOME with default caps and workspace")
    p_doc = sub.add_parser("doctor", help="Run read-only diagnostics for colab-relay setup")
    p_doc.add_argument("--offline", action="store_true", help="Skip live Colab/GCP network checks")
    sub.add_parser("check", help="Interactive/CLI check of colab binary, auth, and live CU balance")
    sub.add_parser("auth-drive", help="Interactive per-VM Google Drive mount consent helper (note: dfs_ephemeral is per-VM)")

    p_link = sub.add_parser("link", help="Link a project folder into colab-relay")
    p_link.add_argument("path")
    p_link.add_argument("project_id", nargs="?")
    p_link.add_argument("--dir", default=".colab_relay")
    p_link.add_argument("--default-gpu", default="L4")
    p_link.add_argument("--mount-drive", action="store_true")
    p_link.add_argument("--setup", default="")

    p_sw = sub.add_parser("stop-warm", help="Stop warm-pool VMs immediately")
    p_sw.add_argument("--project", default=None)
    p_rt = sub.add_parser("retry-batch", help="Reset allocation backoff/hold on a batch and retry immediately")
    p_rt.add_argument("batch_name")
    p_rt.add_argument("--project", default=None)
    sub.add_parser("stop-all", help="Emergency stop of all cr_* Colab VMs")

    args = parser.parse_args()
    relay = Relay()

    if args.cmd == "run":
        relay.run_daemon_loop()
    elif args.cmd == "start-daemon":
        print(json.dumps(relay.start_daemon(), indent=2))
    elif args.cmd == "stop-daemon":
        print(json.dumps(relay.stop_daemon(stop_vms=args.stop_vms), indent=2))
    elif args.cmd == "once":
        print(json.dumps(relay.run_cycle(force_refresh=True), indent=2))
    elif args.cmd in ("status", None):
        st = relay.status_dict(refresh=getattr(args, "refresh", False))
        if getattr(args, "json", False):
            print(json.dumps(st, indent=2))
        else:
            print(f"Daemon: {'RUNNING (PID ' + str(st['daemon_pid']) + ')' if st['daemon_running'] else 'STOPPED'}")
            for k, v in st["load"].items():
                print(f"  {k}={v}")
            if st["warm_pool"]:
                print("Warm Pool:")
                for s, w in st["warm_pool"].items():
                    rem = max(0, int(w["expires_at_ts"] - time.time()))
                    print(f"  {s}: project={w['project_id']} hw={w['accelerator']} ttl_left={rem}s")

            def _fmt_age(age_h):
                return f"{age_h / 24.0:.1f}d ago" if age_h >= 48.0 else f"{age_h:.1f}h ago"

            if st["active_batches"]:
                print("Active Batches:")
                for b in st["active_batches"]:
                    extra = f" ({b['reason']})" if b["reason"] else ""
                    print(f"  {b['project_id']}/{b['name']}: {b['state']} [{b['accelerator']}, bound={b['bound_cu']} CU, {_fmt_age(b['age_hours'])}]{extra}")
            if st["recent_batches"]:
                print("Recent Completed Batches:")
                for b in st["recent_batches"]:
                    stale_tag = " [stale]" if b.get("stale") else ""
                    extra = f" ({b['reason']})" if b["reason"] else ""
                    print(f"  {b['project_id']}/{b['name']}: {b['state']} [{b['accelerator']}, bound={b['bound_cu']} CU, {_fmt_age(b['age_hours'])}]{stale_tag}{extra}")
            if st.get("omitted_old_batches", 0) > 0:
                print(f"  ({st['omitted_old_batches']} older completed batch(es) hidden; pass --json or include_old via MCP to view)")
    elif args.cmd == "init":
        caps_path = os.path.join(relay.home, "caps")
        print(f"Initialized colab-relay home: {relay.home}")
        print(f"  caps:        {caps_path}")
        print(f"  secrets.env: {relay.secrets_path} (optional; copy from secrets.env.example and chmod 600)")
        print("Next steps:")
        print("  1. Install google-colab-cli (`uv tool install google-colab-cli`) and run `colab auth login`.")
        print("  2. (Optional, recommended for L4/A100) Set PUBLIC_API_PROJECT=<your-gcp-project> in caps.")
        print("  3. Run `colab-relay doctor` to verify setup.")
    elif args.cmd == "doctor":
        failures = 0

        def report(status, label, detail):
            nonlocal failures
            if status == "FAIL":
                failures += 1
            print(f"[{status:4s}] {label}: {detail}")

        cbin = colab_bin()
        if os.path.isfile(cbin) and os.access(cbin, os.X_OK):
            report("OK", "colab binary", cbin)
        else:
            report("FAIL", "colab binary", f"not found at {cbin}; install via `uv tool install google-colab-cli`")

        tool_py = colab_tool_python()
        if tool_py:
            report("OK", "colab virtualenv python", tool_py)
        else:
            report("WARN", "colab virtualenv python", "could not detect (Public API & kernel warmup disabled; using tunnel fallback)")

        caps_path = os.path.join(relay.home, "caps")
        caps = relay.load_caps()
        if os.path.isfile(caps_path):
            esc = "blocked (0)" if not caps.get("ALLOW_HIGHER_TIER_FALLBACK") else "ALLOWED (1)"
            report("OK", "caps", f"{caps_path} (higher-tier fallback: {esc}, max_day_cu={caps.get('MAX_DAY_CU')})")
        else:
            report("FAIL", "caps", f"missing at {caps_path}; run `colab-relay init`")

        if os.path.isfile(relay.secrets_path):
            mode = os.stat(relay.secrets_path).st_mode & 0o777
            if mode & 0o077:
                report("WARN", "secrets.env permissions", f"{oct(mode)} is group/world-accessible; run `chmod 600 {relay.secrets_path}`")
            else:
                report("OK", "secrets.env permissions", f"{oct(mode)}")
        else:
            report("OK", "secrets.env", "not present (optional)")

        tmux_bin = shutil.which("tmux") or ("/opt/homebrew/bin/tmux" if os.path.isfile("/opt/homebrew/bin/tmux") else None)
        if tmux_bin:
            report("OK", "tmux", tmux_bin)
        else:
            report("WARN", "tmux", "not found (daemon falls back to detached subprocess)")

        if args.offline:
            report("SKIP", "colab auth & usage", "skipped (--offline)")
            report("SKIP", "PUBLIC_API_PROJECT", "skipped (--offline)")
        else:
            if os.path.isfile(cbin) and os.access(cbin, os.X_OK):
                rc = subprocess.call(
                    [cbin, "--config", relay.sessions_cfg, "--auth", caps["AUTH_MODE"], "usage"],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
                if rc == 0:
                    report("OK", "colab auth & usage", f"authenticated (auth={caps['AUTH_MODE']})")
                else:
                    report("FAIL", "colab auth & usage", f"failed (exit {rc}); run `colab --config {relay.sessions_cfg} --auth {caps['AUTH_MODE']} auth login`")
            else:
                report("SKIP", "colab auth & usage", "colab binary missing")

            proj = caps.get("PUBLIC_API_PROJECT", "")
            helper = os.path.join(relay.lib_dir, "public_api_assign.py")
            if proj and tool_py and os.path.isfile(helper):
                p = subprocess.run(
                    [tool_py, helper, "check", "--config", relay.sessions_cfg, "--auth", caps["AUTH_MODE"], "--project", proj],
                    stdin=subprocess.DEVNULL,
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if p.returncode == 0 and "CR_PUBLIC_CHECK:" in (p.stdout or ""):
                    report("OK", "PUBLIC_API_PROJECT", f"{proj} reachable")
                else:
                    report("WARN", "PUBLIC_API_PROJECT", f"{proj} check failed (enable colaboratory.googleapis.com on that GCP project)")
            elif proj:
                report("WARN", "PUBLIC_API_PROJECT", f"set to {proj}, but colab virtualenv python or helper not detected")
            else:
                report("OK", "PUBLIC_API_PROJECT", "not set (optional; tunnel fallback mode)")

        sys.exit(1 if failures else 0)
    elif args.cmd == "check":
        cbin = colab_bin()
        print(f"colab binary: {cbin} ({'FOUND' if os.path.isfile(cbin) else 'MISSING'})")
        caps = relay.load_caps()
        print(f"session config: {relay.sessions_cfg} (auth={caps['AUTH_MODE']})")
        rc = subprocess.call([cbin, "--config", relay.sessions_cfg, "--auth", caps["AUTH_MODE"], "usage"])
        if rc == 0:
            subprocess.call([cbin, "--config", relay.sessions_cfg, "--auth", caps["AUTH_MODE"], "sessions"])
            relay.run_cycle(force_refresh=True)
            print("\ncolab-relay check PASSED.")
        else:
            sys.exit(rc)
    elif args.cmd == "auth-drive":
        print(
            "NOTE: Google Colab's dfs_ephemeral Drive mount token is scoped to a single VM endpoint and\n"
            "does NOT persist across newly allocated VMs. For unattended headless runs, prefer\n"
            "mount_drive=False + pull_globs + ~/colab-relay/secrets.env (and host-side gdrive sync)."
        )
        cbin = colab_bin()
        caps = relay.load_caps()
        base = [cbin, "--config", relay.sessions_cfg, "--auth", caps["AUTH_MODE"]]
        rc = subprocess.call(base + ["new", "-s", "cr_auth_check"])
        if rc != 0:
            sys.exit(rc)
        try:
            rc = subprocess.call(base + ["drivemount", "-s", "cr_auth_check", "/content/drive"])
        finally:
            subprocess.call(base + ["stop", "-s", "cr_auth_check"])
        sys.exit(rc)
    elif args.cmd == "link":
        res = relay.link_project(
            args.path,
            project_id=args.project_id,
            rel_dir=args.dir,
            default_gpu=args.default_gpu,
            mount_drive=args.mount_drive,
            setup_script=args.setup,
        )
        print(json.dumps(res, indent=2))
    elif args.cmd == "stop-warm":
        print(json.dumps({"stopped": relay.stop_warm(project_id=args.project)}, indent=2))
    elif args.cmd == "retry-batch":
        print(json.dumps({"retried": relay.retry_batch(args.batch_name, project_id=args.project)}, indent=2))
    elif args.cmd == "stop-all":
        print(json.dumps({"stopped": relay.stop_all_relay_vms()}, indent=2))


if __name__ == "__main__":
    main()
