#!/usr/bin/env python3
"""Unit tests for colab-relay allocation classification, fallback, circuit breakers, and orphan reaper."""
import json
import os
import stat
import sys
import tempfile
import unittest

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
SRC_DIR = os.path.join(REPO_ROOT, "src")
if SRC_DIR not in sys.path:
    sys.path.insert(0, SRC_DIR)

# Stub google-colab-cli imports when running unit tests in an environment without colab_cli installed (e.g. CI).
if "colab_cli" not in sys.modules:
    try:
        import colab_cli  # noqa: F401
    except ImportError:
        import types

        _mod_root = types.ModuleType("colab_cli")
        _mod_auth = types.ModuleType("colab_cli.auth")
        _mod_auth.AuthProvider = object
        _mod_client = types.ModuleType("colab_cli.client")
        _mod_client.Accelerator = object
        _mod_client.Shape = object
        _mod_client.Variant = object
        _mod_common = types.ModuleType("colab_cli.common")
        _mod_common.setup_logging = lambda *a, **kw: None
        _mod_common.state = None
        _mod_state = types.ModuleType("colab_cli.state")
        _mod_state.SessionState = object
        for _k, _v in (
            ("colab_cli", _mod_root),
            ("colab_cli.auth", _mod_auth),
            ("colab_cli.client", _mod_client),
            ("colab_cli.common", _mod_common),
            ("colab_cli.state", _mod_state),
        ):
            sys.modules[_k] = _v

from colab_relay import relay as relay_mod
from colab_relay.lib import public_api_assign


class TestClassifyAssignError(unittest.TestCase):
    def test_no_runtimes_deadline(self):
        kind, detail = relay_mod.classify_assign_error(
            "NO_RUNTIMES: CreateAssignment: generic::resource_exhausted: assignWithRetry: after 1 retries: context deadline exceeded"
        )
        self.assertEqual(kind, "HTTP_503")
        self.assertIn("NO_RUNTIMES", detail)
        self.assertIn("deadline exceeded", detail)

    def test_too_many_active_runtimes(self):
        kind, detail = relay_mod.classify_assign_error("TOO_MANY_ACTIVE_RUNTIMES: account already has active runtime")
        self.assertEqual(kind, "HTTP_412")
        self.assertIn("412", detail)

    def test_not_eligible(self):
        kind, detail = relay_mod.classify_assign_error("NOT_ELIGIBLE: no spec for H100")
        self.assertEqual(kind, "HTTP_400")
        self.assertIn("400", detail)

    def test_outcome_5_rate_limit(self):
        kind, _ = relay_mod.classify_assign_error('{"outcome": 5, "msg": "suspected abusive activity"}')
        self.assertEqual(kind, "RATE_LIMITED")

    def test_gfe_html_503(self):
        kind, detail = relay_mod.classify_assign_error(
            "<!DOCTYPE html><html><title>Error 503 (Service Unavailable)!!1</title></html>"
        )
        self.assertEqual(kind, "HTTP_503")
        self.assertIn("30s edge timeout", detail)

    def test_resource_exhausted(self):
        kind, detail = relay_mod.classify_assign_error("RESOURCE_EXHAUSTED: pool busy")
        self.assertEqual(kind, "HTTP_503")
        self.assertIn("RESOURCE_EXHAUSTED", detail)


class TestPublicApiHelpers(unittest.TestCase):
    def test_select_spec_single_shape_fallback(self):
        specs = [
            {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
            {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_STANDARD"},
            {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"},
        ]
        # L4 with high_mem=True falls back to its single SHAPE_STANDARD spec
        self.assertEqual(
            public_api_assign._select_spec(specs, "GPU", "L4", True),
            {"variant": "VARIANT_GPU", "accelerator": "L4", "shape": "SHAPE_STANDARD"},
        )
        # A100 with high_mem=True selects SHAPE_HIGHMEM
        self.assertEqual(
            public_api_assign._select_spec(specs, "GPU", "A100", True),
            {"variant": "VARIANT_GPU", "accelerator": "A100", "shape": "SHAPE_HIGHMEM"},
        )
        # Unlisted GPU raises NOT_ELIGIBLE
        with self.assertRaises(public_api_assign.ApiRefused) as ctx:
            public_api_assign._select_spec(specs, "GPU", "H100", False)
        self.assertEqual(ctx.exception.reason, "NOT_ELIGIBLE")

    def test_extract_reason_and_sanitize(self):
        err = {
            "code": 9,
            "status": "FAILED_PRECONDITION",
            "details": [{"reason": "NO_RUNTIMES"}],
        }
        self.assertEqual(public_api_assign._extract_reason(err), "NO_RUNTIMES")
        self.assertNotIn("ya29.", public_api_assign._sanitize_text("Bearer ya29.secret_tok_1234567890"))


def _write_mock_colab(path, log_path, state_path):
    script = f"""#!/usr/bin/env python3
import json, os, sys

LOG = {log_path!r}
STATE = {state_path!r}

args = sys.argv[1:]
# Strip global flags --config X --auth Y
cmd_args = []
i = 0
while i < len(args):
    if args[i] in ("--config", "--auth"):
        i += 2
    else:
        cmd_args.append(args[i])
        i += 1

with open(LOG, "a") as f:
    f.write(json.dumps(cmd_args) + "\\n")

with open(STATE) as f:
    st = json.load(f)

cmd = cmd_args[0] if cmd_args else ""
if cmd == "usage":
    print("Current balance: 900.0")
    print("Usage rate: 0.0")
    print("Active assignments: " + str(len(st.get("sessions", []))))
    print("Eligible GPUs: L4, G4, A100, T4")
    print("Eligible TPUs: V5E1, V6E1")
    sys.exit(0)
if cmd == "sessions":
    if not st.get("sessions"):
        print("[colab] No active sessions found on server.")
    else:
        for s in st["sessions"]:
            print(s)
    sys.exit(0)
if cmd == "new":
    hw = "CPU"
    if "--gpu" in cmd_args:
        hw = cmd_args[cmd_args.index("--gpu") + 1]
    name = cmd_args[cmd_args.index("-s") + 1]
    resp = st.get("new_responses", {{}}).get(hw, {{"rc": 1, "stderr": "HTTP 503 Service Unavailable"}})
    if resp.get("spawn_orphan"):
        st.setdefault("sessions", []).append(f"[{{name}}] gpu-{{hw.lower()}}-orphan | Hardware: {{hw}} | Shape: Standard | Variant: GPU")
        with open(STATE, "w") as f:
            json.dump(st, f)
    if resp["rc"] != 0:
        sys.stderr.write(resp.get("stderr", "") + "\\n")
        sys.exit(resp["rc"])
    print("[colab] Session READY.")
    sys.exit(0)
if cmd == "upload":
    sys.exit(0)
if cmd == "exec":
    print('{{"launched": true, "pid": 123}}')
    sys.exit(0)
if cmd == "stop":
    name = cmd_args[cmd_args.index("-s") + 1]
    st["sessions"] = [s for s in st.get("sessions", []) if not s.startswith(f"[{{name}}]")]
    with open(STATE, "w") as f:
        json.dump(st, f)
    sys.exit(0)
sys.exit(0)
"""
    with open(path, "w") as f:
        f.write(script)
    os.chmod(path, os.stat(path).st_mode | stat.S_IXUSR)


class TestRelayAllocationAndReaper(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.home = os.path.join(self.tmp.name, "relay_home")
        os.makedirs(self.home, exist_ok=True)
        # Copy remote/ files from the repo package so build_payload_tar works
        os.makedirs(os.path.join(self.home, "remote"), exist_ok=True)
        remote_src = os.path.join(SRC_DIR, "colab_relay", "remote")
        for fn in ("run_batch.py", "worker.py"):
            with open(os.path.join(remote_src, fn), "rb") as src:
                with open(os.path.join(self.home, "remote", fn), "wb") as dst:
                    dst.write(src.read())
        self.mock_bin = os.path.join(self.tmp.name, "mock_colab")
        self.mock_log = os.path.join(self.tmp.name, "mock.log")
        self.mock_state = os.path.join(self.tmp.name, "mock_state.json")
        self.old_bin = os.environ.get("COLAB_BIN")
        os.environ["COLAB_BIN"] = self.mock_bin
        self.relay = relay_mod.Relay(home=self.home)

    def tearDown(self):
        if self.old_bin is None:
            os.environ.pop("COLAB_BIN", None)
        else:
            os.environ["COLAB_BIN"] = self.old_bin
        self.tmp.cleanup()

    def _read_calls(self):
        if not os.path.isfile(self.mock_log):
            return []
        with open(self.mock_log, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def _submit_script_batch(self, name, gpu, fallback):
        outbox = os.path.join(self.home, "jobs", ".colab_relay", "outbox")
        os.makedirs(outbox, exist_ok=True)
        with open(os.path.join(outbox, f"{name}.batch"), "w") as f:
            f.write(
                f"MODE=script\nGPU={gpu}\nGPU_FALLBACK={','.join(fallback)}\n"
                "TIME=00:10:00\nTHROTTLE=1\nMOUNT_DRIVE=0\n"
            )
        with open(os.path.join(outbox, f"{name}.json"), "w") as f:
            json.dump({"mode": "script", "command": ["echo", "hi"]}, f)

    def test_fallback_succeeds_on_t4(self):
        with open(self.mock_state, "w") as f:
            json.dump(
                {
                    "sessions": [],
                    "new_responses": {
                        "L4": {"rc": 1, "stderr": "HTTP 503 Service Unavailable"},
                        "T4": {"rc": 0},
                    },
                },
                f,
            )
        _write_mock_colab(self.mock_bin, self.mock_log, self.mock_state)
        self._submit_script_batch("b_fb", "L4", ["T4"])
        self.relay.run_cycle(force_refresh=True)
        calls = self._read_calls()
        new_gpus = [c[c.index("--gpu") + 1] for c in calls if c[0] == "new"]
        self.assertEqual(new_gpus, ["L4", "T4"])
        rs = relay_mod.read_json(self.relay.runtime_state_path, {})
        self.assertEqual(rs["batches"]["default/b_fb"]["accelerator"], "T4")
        self.assertEqual(rs["batches"]["default/b_fb"]["tasks"]["0"]["state"], "RUNNING")

    def test_rate_limit_halts_without_fallback(self):
        with open(self.mock_state, "w") as f:
            json.dump(
                {
                    "sessions": [],
                    "new_responses": {
                        "L4": {"rc": 1, "stderr": '{"outcome": 5, "msg": "abusive activity"}'},
                        "T4": {"rc": 0},
                    },
                },
                f,
            )
        _write_mock_colab(self.mock_bin, self.mock_log, self.mock_state)
        self._submit_script_batch("b_rl", "L4", ["T4"])
        self.relay.run_cycle(force_refresh=True)
        calls = self._read_calls()
        new_gpus = [c[c.index("--gpu") + 1] for c in calls if c[0] == "new"]
        self.assertEqual(new_gpus, ["L4"])
        rs = relay_mod.read_json(self.relay.runtime_state_path, {})
        self.assertEqual(rs["batches"]["default/b_rl"]["state"], "HELD_RATE_LIMIT")

    def test_412_halts_without_fallback(self):
        with open(self.mock_state, "w") as f:
            json.dump(
                {
                    "sessions": [],
                    "new_responses": {
                        "L4": {"rc": 1, "stderr": "HTTP 412 Precondition Failed"},
                        "T4": {"rc": 0},
                    },
                },
                f,
            )
        _write_mock_colab(self.mock_bin, self.mock_log, self.mock_state)
        self._submit_script_batch("b_412", "L4", ["T4"])
        self.relay.run_cycle(force_refresh=True)
        calls = self._read_calls()
        new_gpus = [c[c.index("--gpu") + 1] for c in calls if c[0] == "new"]
        self.assertEqual(new_gpus, ["L4"])

    def test_failed_alloc_sets_vms_mutated_and_reaps_orphan(self):
        with open(self.mock_state, "w") as f:
            json.dump(
                {
                    "sessions": [],
                    "new_responses": {
                        "L4": {"rc": 1, "stderr": "HTTP 503 Service Unavailable", "spawn_orphan": True},
                    },
                },
                f,
            )
        _write_mock_colab(self.mock_bin, self.mock_log, self.mock_state)
        self._submit_script_batch("b_orph", "L4", [])
        self.relay.run_cycle(force_refresh=True)
        calls = self._read_calls()
        # Must re-fetch sessions after failed alloc AND stop the spawned cr_* orphan immediately!
        stop_calls = [c for c in calls if c[0] == "stop"]
        self.assertEqual(len(stop_calls), 1)
        with open(self.mock_state, encoding="utf-8") as f:
            st_after = json.load(f)
        self.assertEqual(st_after["sessions"], [])
        # LOAD should record ALLOC_MODE=tunnel and ALLOW_HIGHER_TIER_FALLBACK=0 by default
        with open(self.relay.load_path, encoding="utf-8") as f:
            load_txt = f.read()
        self.assertIn("ALLOC_MODE=tunnel", load_txt)
        self.assertIn("ALLOW_HIGHER_TIER_FALLBACK=0", load_txt)

    def test_blocks_higher_tier_fallbacks_by_default(self):
        self.assertEqual(relay_mod.cu_rate_for("G4", False), 12.0)
        self.assertEqual(relay_mod.cu_rate_for("G4", True), 12.0)
        with open(self.mock_state, "w") as f:
            json.dump(
                {
                    "sessions": [],
                    "new_responses": {
                        "L4": {"rc": 1, "stderr": "HTTP 503 Service Unavailable"},
                        "G4": {"rc": 0},
                        "A100": {"rc": 0},
                        "H100": {"rc": 0},
                    },
                },
                f,
            )
        _write_mock_colab(self.mock_bin, self.mock_log, self.mock_state)
        self._submit_script_batch("b_no_esc", "L4", ["G4", "A100:high_mem", "A100", "H100"])
        self.relay.run_cycle(force_refresh=True)
        calls = self._read_calls()
        new_gpus = [c[c.index("--gpu") + 1] for c in calls if c[0] == "new"]
        self.assertEqual(new_gpus, ["L4"])
        rs = relay_mod.read_json(self.relay.runtime_state_path, {})
        b = rs["batches"]["default/b_no_esc"]
        self.assertEqual([c["accelerator"] for c in b["candidates"]], ["L4"])
        self.assertEqual(len(b["dropped_fallbacks"]), 4)
        self.assertEqual(b["accelerator"], "L4")

    def test_strips_higher_tier_keeps_lower_tier_fallback(self):
        with open(self.mock_state, "w") as f:
            json.dump(
                {
                    "sessions": [],
                    "new_responses": {
                        "L4": {"rc": 1, "stderr": "HTTP 503 Service Unavailable"},
                        "A100": {"rc": 0},
                        "T4": {"rc": 0},
                    },
                },
                f,
            )
        _write_mock_colab(self.mock_bin, self.mock_log, self.mock_state)
        self._submit_script_batch("b_mixed", "L4", ["A100", "T4"])
        self.relay.run_cycle(force_refresh=True)
        calls = self._read_calls()
        new_gpus = [c[c.index("--gpu") + 1] for c in calls if c[0] == "new"]
        self.assertEqual(new_gpus, ["L4", "T4"])
        rs = relay_mod.read_json(self.relay.runtime_state_path, {})
        b = rs["batches"]["default/b_mixed"]
        self.assertEqual([c["accelerator"] for c in b["candidates"]], ["L4", "T4"])
        self.assertEqual(b["accelerator"], "T4")
        self.assertEqual(b["tasks"]["0"]["state"], "RUNNING")

    def test_allow_higher_tier_fallback_opt_in(self):
        with open(os.path.join(self.home, "caps"), "w") as f:
            f.write("ALLOWED_ACCELERATORS=CPU,T4,L4,G4,A100\nALLOW_HIGHER_TIER_FALLBACK=1\n")
        with open(self.mock_state, "w") as f:
            json.dump(
                {
                    "sessions": [],
                    "new_responses": {
                        "L4": {"rc": 1, "stderr": "HTTP 503 Service Unavailable"},
                        "A100": {"rc": 0},
                    },
                },
                f,
            )
        _write_mock_colab(self.mock_bin, self.mock_log, self.mock_state)
        self._submit_script_batch("b_opt_in", "L4", ["A100"])
        self.relay.run_cycle(force_refresh=True)
        calls = self._read_calls()
        new_gpus = [c[c.index("--gpu") + 1] for c in calls if c[0] == "new"]
        self.assertEqual(new_gpus, ["L4", "A100"])
        rs = relay_mod.read_json(self.relay.runtime_state_path, {})
        self.assertEqual(rs["batches"]["default/b_opt_in"]["accelerator"], "A100")
        with open(self.relay.load_path, encoding="utf-8") as f:
            load_txt = f.read()
        self.assertIn("ALLOW_HIGHER_TIER_FALLBACK=1", load_txt)

    def test_l4_cu_rate_updated(self):
        self.assertEqual(relay_mod.cu_rate_for("L4", False), 3.0)
        self.assertEqual(relay_mod.cu_rate_for("L4", True), 3.0)

    def test_run_colab_sets_request_timeout_and_preserves_partial_stderr(self):
        script_path = os.path.join(self.tmp.name, "env_timeout_mock")
        with open(script_path, "w") as f:
            f.write(
                "#!/usr/bin/env python3\n"
                "import os, sys, time\n"
                "if 'check-env' in sys.argv:\n"
                "    print(os.environ.get('REQUEST_TIMEOUT', ''))\n"
                "    sys.exit(0)\n"
                "sys.stderr.write('partial_hang_marker ya29.secret_tok_999999\\n')\n"
                "sys.stderr.flush()\n"
                "time.sleep(10)\n"
            )
        os.chmod(script_path, os.stat(script_path).st_mode | stat.S_IXUSR)
        os.environ["COLAB_BIN"] = script_path
        proc = self.relay.run_colab(["check-env"], timeout=120)
        self.assertEqual(proc.returncode, 0)
        self.assertGreaterEqual(int(proc.stdout.strip()), 30)
        import subprocess
        with self.assertRaises(subprocess.TimeoutExpired) as ctx:
            self.relay.run_colab(["hang"], timeout=1)
        red = relay_mod._redact_snippet(ctx.exception.stderr)
        self.assertIn("partial_hang_marker", red)
        self.assertNotIn("ya29.", red)

    def test_launch_task_timeout_reports_partial_stderr_and_launch_ok(self):
        import subprocess
        from unittest.mock import patch

        proj = self.relay.list_projects()[0]
        b_meta = {"name": "b_to", "mode": "script", "per_task": 1, "walltime_sec": 600}
        outbox = os.path.join(proj["dir"], "outbox")
        os.makedirs(outbox, exist_ok=True)
        with open(os.path.join(outbox, "b_to.json"), "w") as f:
            json.dump({"mode": "script", "command": ["echo", "hi"]}, f)
        caps = self.relay.load_caps()

        def fake_timeout(args, timeout=120, auth_mode=None, extra_env=None):
            if args[0] == "upload":
                return subprocess.CompletedProcess(args, 0, "", "")
            raise subprocess.TimeoutExpired(
                ["colab"] + args, timeout, output="out_trace", stderr="ws_stuck_detail"
            )

        with patch.object(self.relay, "run_colab", side_effect=fake_timeout):
            with self.assertRaises(RuntimeError) as ctx:
                self.relay.launch_task_on_vm(proj, b_meta, 0, "cr_test", caps)
        self.assertIn("bootstrap exec timed out", str(ctx.exception))
        self.assertIn("ws_stuck_detail", str(ctx.exception))

        def fake_ok(args, timeout=120, auth_mode=None, extra_env=None):
            if args[0] == "upload":
                return subprocess.CompletedProcess(args, 0, "", "")
            return subprocess.CompletedProcess(args, 0, '{"launched": true, "pid": 123}\n', "")

        with patch.object(self.relay, "run_colab", side_effect=fake_ok):
            self.relay.launch_task_on_vm(proj, b_meta, 0, "cr_test", caps)

    def test_colab_tool_python_dynamic_shebang_and_mock_override(self):
        # Mock override must return None
        self.assertIsNone(relay_mod.colab_tool_python())
        # Without COLAB_BIN, reads shebang of discovered `colab` binary
        fake_dir = os.path.join(self.tmp.name, "bin")
        os.makedirs(fake_dir, exist_ok=True)
        fake_colab = os.path.join(fake_dir, "colab")
        with open(fake_colab, "w", encoding="utf-8") as f:
            f.write(f"#!{sys.executable}\nprint('hi')\n")
        os.chmod(fake_colab, 0o755)
        old_path = os.environ.get("PATH", "")
        old_cbin = os.environ.pop("COLAB_BIN", None)
        os.environ["PATH"] = fake_dir + os.pathsep + old_path
        try:
            self.assertEqual(relay_mod.colab_tool_python(), sys.executable)
        finally:
            os.environ["PATH"] = old_path
            if old_cbin is not None:
                os.environ["COLAB_BIN"] = old_cbin

    def test_init_and_doctor_offline(self):
        import subprocess
        env = dict(os.environ)
        fresh_home = os.path.join(self.tmp.name, "fresh_home")
        env["COLAB_RELAY_HOME"] = fresh_home
        env["PYTHONPATH"] = SRC_DIR
        env["COLAB_BIN"] = self.mock_bin
        _write_mock_colab(self.mock_bin, self.mock_log, self.mock_state)
        with open(self.mock_state, "w", encoding="utf-8") as f:
            json.dump({"sessions": []}, f)
        r_init = subprocess.run([sys.executable, "-m", "colab_relay.relay", "init"], env=env, capture_output=True, text=True)
        self.assertEqual(r_init.returncode, 0, r_init.stderr)
        self.assertTrue(os.path.isfile(os.path.join(fresh_home, "caps")))
        self.assertTrue(os.path.isfile(os.path.join(fresh_home, "secrets.env.example")))
        r_doc = subprocess.run(
            [sys.executable, "-m", "colab_relay.relay", "doctor", "--offline"],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(r_doc.returncode, 0, r_doc.stdout + r_doc.stderr)
        self.assertIn("[OK  ] colab binary", r_doc.stdout)
        self.assertIn("[SKIP] colab auth & usage", r_doc.stdout)

    def test_probe_artifact_rejects_traversal_and_symlinks(self):
        import io
        import subprocess
        import tarfile
        from unittest.mock import patch

        proj = self.relay.list_projects()[0]
        b_state = {
            "project_id": proj["id"],
            "name": "b_art_safe",
            "mode": "script",
            "n_tasks": 1,
            "tasks": {"0": {"session": "cr_sess", "log_offset": 0, "pulled_results": []}},
        }
        tinfo = b_state["tasks"]["0"]

        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            good_bytes = b"safe-payload"
            gi = tarfile.TarInfo("artifacts/sub/good.txt")
            gi.size = len(good_bytes)
            tf.addfile(gi, io.BytesIO(good_bytes))

            evil_bytes = b"pwned"
            ei = tarfile.TarInfo("artifacts/../../escaped.txt")
            ei.size = len(evil_bytes)
            tf.addfile(ei, io.BytesIO(evil_bytes))

            sym = tarfile.TarInfo("artifacts/evil_link")
            sym.type = tarfile.SYMTYPE
            sym.linkname = "/etc/passwd"
            tf.addfile(sym)

        tar_bytes = buf.getvalue()

        def fake_run_colab(args, timeout=120, auth_mode=None, extra_env=None):
            if args[0] == "exec":
                payload = {"done": False, "done_info": None, "new_log_bytes": 0, "new_results": [], "has_tar": True, "skipped_mb": 0}
                return subprocess.CompletedProcess(args, 0, "CR_PROBE_JSON:" + json.dumps(payload) + "\n", "")
            if args[0] == "download":
                with open(args[4], "wb") as out_f:
                    out_f.write(tar_bytes)
                return subprocess.CompletedProcess(args, 0, "", "")
            return subprocess.CompletedProcess(args, 0, "", "")

        with patch.object(self.relay, "run_colab", side_effect=fake_run_colab):
            res = self.relay.probe_and_pull_task(proj, b_state, 0, tinfo, self.relay.load_caps())
        self.assertTrue(res["has_tar"])
        inbox_dir = os.path.join(proj["dir"], "inbox", "b_art_safe")
        self.assertTrue(os.path.isfile(os.path.join(inbox_dir, "artifacts", "sub", "good.txt")))
        self.assertFalse(os.path.exists(os.path.join(inbox_dir, "escaped.txt")))
        self.assertFalse(os.path.exists(os.path.join(inbox_dir, "artifacts", "evil_link")))

    def test_daemon_loop_survives_run_cycle_exception(self):
        import signal
        from unittest.mock import patch

        with open(os.path.join(self.home, "caps"), "w", encoding="utf-8") as f:
            f.write("POLL_SEC=0\n")

        calls = {"n": 0}

        def flaky_cycle(force_refresh=False):
            calls["n"] += 1
            if calls["n"] == 1:
                raise RuntimeError("boom ya29.secret_tok_123456")
            os.kill(os.getpid(), signal.SIGTERM)
            return {"active_vms": 0, "warm_vms": 0, "held_batches": 0, "live_usage": {"ok": True}}

        orig_sigint = signal.getsignal(signal.SIGINT)
        orig_sigterm = signal.getsignal(signal.SIGTERM)
        orig_sigusr1 = signal.getsignal(signal.SIGUSR1)
        try:
            with patch.object(self.relay, "run_cycle", side_effect=flaky_cycle):
                self.relay.run_daemon_loop()
        finally:
            signal.signal(signal.SIGINT, orig_sigint)
            signal.signal(signal.SIGTERM, orig_sigterm)
            signal.signal(signal.SIGUSR1, orig_sigusr1)

        self.assertEqual(calls["n"], 2)
        with open(self.relay.log_path, encoding="utf-8") as f:
            log_txt = f.read()
        self.assertIn("[daemon-error]", log_txt)
        self.assertIn("boom", log_txt)
        self.assertNotIn("ya29.", log_txt)
        self.assertIn("signal=SIGTERM", log_txt)

    def test_probe_handles_rm_timeout_without_losing_offset(self):
        import io
        import subprocess
        import tarfile
        from unittest.mock import patch

        proj = self.relay.list_projects()[0]
        b_state = {
            "project_id": proj["id"],
            "name": "b_rm_to",
            "mode": "script",
            "n_tasks": 1,
            "tasks": {"0": {"session": "cr_sess", "log_offset": 0, "pulled_results": []}},
        }
        tinfo = b_state["tasks"]["0"]

        buf = io.BytesIO()
        chunk = b"line1\nline2\n"
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            ti = tarfile.TarInfo("log_chunk.bin")
            ti.size = len(chunk)
            tf.addfile(ti, io.BytesIO(chunk))
        tar_bytes = buf.getvalue()

        def fake_run_colab(args, timeout=120, auth_mode=None, extra_env=None):
            if args[0] == "exec":
                payload = {"done": False, "done_info": None, "new_log_bytes": len(chunk), "new_results": [], "has_tar": True, "skipped_mb": 0}
                return subprocess.CompletedProcess(args, 0, "CR_PROBE_JSON:" + json.dumps(payload) + "\n", "")
            if args[0] == "download":
                with open(args[4], "wb") as out_f:
                    out_f.write(tar_bytes)
                return subprocess.CompletedProcess(args, 0, "", "")
            if args[0] == "rm":
                raise subprocess.TimeoutExpired(["colab"] + args, 30)
            return subprocess.CompletedProcess(args, 0, "", "")

        with patch.object(self.relay, "run_colab", side_effect=fake_run_colab):
            res = self.relay.probe_and_pull_task(proj, b_state, 0, tinfo, self.relay.load_caps())
        self.assertTrue(res["has_tar"])
        self.assertEqual(tinfo["log_offset"], len(chunk))
        inbox_log = os.path.join(proj["dir"], "inbox", "b_rm_to", "stdout.log")
        with open(inbox_log, "rb") as f:
            self.assertEqual(f.read(), chunk)
        with open(self.relay.log_path, encoding="utf-8") as f:
            self.assertIn("[probe-rm-warn]", f.read())

    def test_probe_handles_download_timeout_and_corrupt_tar_preserving_offset(self):
        import subprocess
        from unittest.mock import patch

        proj = self.relay.list_projects()[0]
        b_state = {
            "project_id": proj["id"],
            "name": "b_dl_err",
            "mode": "script",
            "n_tasks": 1,
            "tasks": {"0": {"session": "cr_sess", "log_offset": 42, "pulled_results": []}},
        }
        tinfo = b_state["tasks"]["0"]

        def fake_dl_timeout(args, timeout=120, auth_mode=None, extra_env=None):
            if args[0] == "exec":
                payload = {"done": False, "done_info": None, "new_log_bytes": 10, "new_results": [], "has_tar": True, "skipped_mb": 0}
                return subprocess.CompletedProcess(args, 0, "CR_PROBE_JSON:" + json.dumps(payload) + "\n", "")
            if args[0] == "download":
                raise subprocess.TimeoutExpired(["colab"] + args, 180)
            return subprocess.CompletedProcess(args, 0, "", "")

        with patch.object(self.relay, "run_colab", side_effect=fake_dl_timeout):
            res = self.relay.probe_and_pull_task(proj, b_state, 0, tinfo, self.relay.load_caps())
        self.assertIn("transient_error", res)
        self.assertEqual(tinfo["log_offset"], 42)

        def fake_corrupt_tar(args, timeout=120, auth_mode=None, extra_env=None):
            if args[0] == "exec":
                payload = {"done": False, "done_info": None, "new_log_bytes": 10, "new_results": [], "has_tar": True, "skipped_mb": 0}
                return subprocess.CompletedProcess(args, 0, "CR_PROBE_JSON:" + json.dumps(payload) + "\n", "")
            if args[0] == "download":
                with open(args[4], "wb") as out_f:
                    out_f.write(b"not-a-valid-gzip-tarball")
                return subprocess.CompletedProcess(args, 0, "", "")
            return subprocess.CompletedProcess(args, 0, "", "")

        with patch.object(self.relay, "run_colab", side_effect=fake_corrupt_tar):
            res2 = self.relay.probe_and_pull_task(proj, b_state, 0, tinfo, self.relay.load_caps())
        self.assertIn("transient_error", res2)
        self.assertEqual(tinfo["log_offset"], 42)
        self.assertFalse(os.path.exists(os.path.join(proj["dir"], "inbox", "b_dl_err", "stdout.log")))

    def test_probe_force_pull_artifacts_on_timeout(self):
        import subprocess
        from unittest.mock import patch

        proj = self.relay.list_projects()[0]
        outbox = os.path.join(proj["dir"], "outbox")
        os.makedirs(outbox, exist_ok=True)
        with open(os.path.join(outbox, "b_fp.json"), "w", encoding="utf-8") as f:
            json.dump({"mode": "script", "pull_globs": ["ckpts/**"]}, f)
        b_state = {
            "project_id": proj["id"],
            "name": "b_fp",
            "mode": "script",
            "n_tasks": 1,
            "tasks": {"0": {"session": "cr_sess", "log_offset": 0, "pulled_results": []}},
        }
        tinfo = b_state["tasks"]["0"]
        captured = {"code": ""}

        def fake_exec(args, timeout=120, auth_mode=None, extra_env=None):
            if args[0] == "exec":
                fpath = args[args.index("-f") + 1]
                with open(fpath, encoding="utf-8") as pf:
                    captured["code"] = pf.read()
                payload = {"done": False, "done_info": None, "new_log_bytes": 0, "new_results": [], "has_tar": False, "skipped_mb": 0, "synced_artifacts": True}
                return subprocess.CompletedProcess(args, 0, "CR_PROBE_JSON:" + json.dumps(payload) + "\n", "")
            return subprocess.CompletedProcess(args, 0, "", "")

        with patch.object(self.relay, "run_colab", side_effect=fake_exec):
            self.relay.probe_and_pull_task(proj, b_state, 0, tinfo, self.relay.load_caps(), force_pull_artifacts=True)
        self.assertIn("want_artifacts_now = True", captured["code"])
        self.assertGreater(tinfo.get("last_art_sync_ts", 0), 0)

    def test_status_dict_splits_active_and_filters_old_batches(self):
        import time

        now_ts = time.time()
        rstate = {
            "batches": {
                "default/b_run": {
                    "project_id": "default",
                    "name": "b_run",
                    "mode": "script",
                    "state": "RUNNING",
                    "accelerator": "L4",
                    "bound_cu": 1.0,
                    "submitted_ts": now_ts - 600,
                },
                "default/b_recent": {
                    "project_id": "default",
                    "name": "b_recent",
                    "mode": "script",
                    "state": "DONE",
                    "accelerator": "L4",
                    "bound_cu": 0.5,
                    "submitted_ts": now_ts - 7500,
                    "ended_ts": now_ts - 7200,
                },
                "default/b_stale": {
                    "project_id": "default",
                    "name": "b_stale",
                    "mode": "script",
                    "state": "DONE",
                    "accelerator": "L4",
                    "bound_cu": 0.5,
                    "submitted_ts": now_ts - 49 * 3600,
                    "ended_ts": now_ts - 48 * 3600,
                },
                "default/b_old": {
                    "project_id": "default",
                    "name": "b_old",
                    "mode": "script",
                    "state": "DONE",
                    "accelerator": "L4",
                    "bound_cu": 0.5,
                    "submitted_ts": now_ts - 16 * 86400,
                    "ended_ts": now_ts - 15 * 86400,
                },
            }
        }
        relay_mod.atomic_write_json(self.relay.runtime_state_path, rstate)
        relay_mod.atomic_write(self.relay.load_path, "AUTH_OK=1\n")

        st = self.relay.status_dict(refresh=False)
        self.assertEqual([b["name"] for b in st["active_batches"]], ["b_run"])
        self.assertFalse(st["active_batches"][0]["stale"])
        self.assertEqual([b["name"] for b in st["recent_batches"]], ["b_recent", "b_stale"])
        self.assertFalse(st["recent_batches"][0]["stale"])
        self.assertTrue(st["recent_batches"][1]["stale"])
        self.assertEqual(st["omitted_old_batches"], 1)

        st_all = self.relay.status_dict(refresh=False, include_old=True)
        self.assertEqual([b["name"] for b in st_all["recent_batches"]], ["b_recent", "b_stale", "b_old"])
        self.assertEqual(st_all["omitted_old_batches"], 0)

    def test_mcp_batch_status_caps_artifacts_and_flags_stale(self):
        import datetime
        import time
        from colab_relay import mcp_server

        proj = self.relay.list_projects()[0]
        inbox = os.path.join(proj["dir"], "inbox", "b_many_art")
        art_dir = os.path.join(inbox, "artifacts")
        os.makedirs(art_dir, exist_ok=True)
        for i in range(75):
            with open(os.path.join(art_dir, f"f_{i:03d}.json"), "w", encoding="utf-8") as f:
                f.write("{}")
        old_ts = time.time() - 30 * 3600
        old_iso = datetime.datetime.fromtimestamp(old_ts, tz=datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        status_path = os.path.join(inbox, "STATUS")
        with open(status_path, "w", encoding="utf-8") as f:
            f.write(f"STATE=DONE\nUPDATED={old_iso}\n")
        os.utime(status_path, (old_ts, old_ts))

        old_home = mcp_server.RELAY_HOME
        mcp_server.RELAY_HOME = self.home
        try:
            res = mcp_server._handle_tool("colab_relay_batch_status", {"name": "b_many_art", "project": proj["id"]})
        finally:
            mcp_server.RELAY_HOME = old_home
        self.assertEqual(res["artifact_count"], 75)
        self.assertEqual(len(res["artifacts"]), 50)
        self.assertTrue(res["artifacts_truncated"])
        self.assertTrue(res["stale"])
        self.assertGreaterEqual(res["age_hours"], 29.0)

    def test_default_max_concurrent_vms_one_queues_fifo_and_cancels_queued(self):
        import time

        self.assertEqual(self.relay.load_caps()["MAX_CONCURRENT_VMS"], 1)
        with open(self.mock_state, "w", encoding="utf-8") as f:
            json.dump({"sessions": [], "new_responses": {"L4": {"rc": 0}}}, f)
        _write_mock_colab(self.mock_bin, self.mock_log, self.mock_state)

        outbox = os.path.join(self.home, "jobs", ".colab_relay", "outbox")
        self._submit_script_batch("b_q1", "L4", [])
        self._submit_script_batch("b_q2", "L4", [])
        self._submit_script_batch("b_q3", "L4", [])
        # Ensure deterministic submission order via mtime
        base = time.time() - 10
        for idx, nm in enumerate(("b_q1", "b_q2", "b_q3")):
            os.utime(os.path.join(outbox, f"{nm}.batch"), (base + idx, base + idx))

        summary = self.relay.run_cycle(force_refresh=True)
        self.assertEqual(summary["active_vms"], 1)
        self.assertEqual(summary["queued_batches"], 2)

        calls = self._read_calls()
        self.assertEqual(sum(1 for c in calls if c[0] == "new"), 1)

        rs = relay_mod.read_json(self.relay.runtime_state_path, {})
        self.assertEqual(rs["batches"]["default/b_q1"]["state"], "RUNNING")
        self.assertEqual(rs["batches"]["default/b_q2"]["state"], "QUEUED")
        self.assertEqual(rs["batches"]["default/b_q2"]["queue_pos"], 1)
        self.assertEqual(rs["batches"]["default/b_q2"]["tasks"]["0"]["launch_attempts"], 0)
        self.assertEqual(rs["batches"]["default/b_q3"]["state"], "QUEUED")
        self.assertEqual(rs["batches"]["default/b_q3"]["queue_pos"], 2)
        self.assertNotIn("started_ts", rs["batches"]["default/b_q2"])

        st_q2 = relay_mod.parse_kv_file(os.path.join(self.home, "jobs", ".colab_relay", "inbox", "b_q2", "STATUS"))
        self.assertEqual(st_q2["STATE"], "QUEUED")
        self.assertEqual(st_q2["QUEUE_POS"], "1")
        self.assertEqual(st_q2["ELAPSED_S"], "0.0")

        load_kv = relay_mod.parse_kv_file(self.relay.load_path)
        self.assertEqual(load_kv["QUEUED_BATCHES"], "2")

        st_dict = self.relay.status_dict(refresh=False)
        self.assertEqual([b["name"] for b in st_dict["active_batches"]], ["b_q1", "b_q2", "b_q3"])
        self.assertEqual(st_dict["active_batches"][1]["queue_position"], 1)
        self.assertEqual(st_dict["active_batches"][2]["queue_position"], 2)

        # Cancel b_q2 while queued -> transitions to CANCELLED and b_q3 becomes #1
        with open(os.path.join(outbox, "b_q2.cancel"), "w", encoding="utf-8") as f:
            f.write("cancel\n")
        # Also mark b_q1's task as DONE in runtime_state to simulate completion on the next cycle
        rs["batches"]["default/b_q1"]["state"] = "DONE"
        rs["batches"]["default/b_q1"]["ended_ts"] = time.time()
        rs["batches"]["default/b_q1"]["tasks"]["0"]["state"] = "DONE"
        relay_mod.atomic_write_json(self.relay.runtime_state_path, rs)

        summary2 = self.relay.run_cycle(force_refresh=True)
        rs2 = relay_mod.read_json(self.relay.runtime_state_path, {})
        self.assertEqual(rs2["batches"]["default/b_q2"]["state"], "CANCELLED")
        self.assertEqual(rs2["batches"]["default/b_q3"]["state"], "RUNNING")
        self.assertIsNone(rs2["batches"]["default/b_q3"].get("queue_pos"))
        self.assertEqual(summary2["active_vms"], 1)
        self.assertEqual(summary2["queued_batches"], 0)

    def test_http_412_with_active_session_waits_without_burning_attempts(self):
        with open(os.path.join(self.home, "caps"), "w", encoding="utf-8") as f:
            f.write("MAX_CONCURRENT_VMS=2\nALLOWED_ACCELERATORS=CPU,T4,L4\n")
        with open(self.mock_state, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "sessions": ["[browser_nb] gpu-l4-ext | Hardware: L4 | Shape: Standard | Variant: GPU"],
                    "new_responses": {"L4": {"rc": 1, "stderr": "TOO_MANY_ACTIVE_RUNTIMES: HTTP 412"}},
                },
                f,
            )
        _write_mock_colab(self.mock_bin, self.mock_log, self.mock_state)
        self._submit_script_batch("b_wait412", "L4", [])

        # Cycle 1: hits 412 once, sees 1 active external session -> parks in QUEUED with 0 launch_attempts
        self.relay.run_cycle(force_refresh=True)
        rs = relay_mod.read_json(self.relay.runtime_state_path, {})
        b = rs["batches"]["default/b_wait412"]
        self.assertEqual(b["state"], "QUEUED")
        self.assertEqual(b["tasks"]["0"]["launch_attempts"], 0)
        self.assertEqual(b["tasks"]["0"]["wait_for_session_drop_from"], 1)
        self.assertEqual(sum(1 for c in self._read_calls() if c[0] == "new"), 1)

        # Cycles 2 & 3 while external session still active -> ZERO extra `colab new` calls!
        self.relay.run_cycle(force_refresh=True)
        self.relay.run_cycle(force_refresh=True)
        self.assertEqual(sum(1 for c in self._read_calls() if c[0] == "new"), 1)
        rs_mid = relay_mod.read_json(self.relay.runtime_state_path, {})
        self.assertEqual(rs_mid["batches"]["default/b_wait412"]["state"], "QUEUED")
        self.assertEqual(rs_mid["batches"]["default/b_wait412"]["tasks"]["0"]["launch_attempts"], 0)

        # External session ends -> batch launches immediately on the next cycle!
        with open(self.mock_state, "w", encoding="utf-8") as f:
            json.dump({"sessions": [], "new_responses": {"L4": {"rc": 0}}}, f)
        self.relay.run_cycle(force_refresh=True)
        rs_done = relay_mod.read_json(self.relay.runtime_state_path, {})
        self.assertEqual(rs_done["batches"]["default/b_wait412"]["state"], "RUNNING")
        self.assertEqual(rs_done["batches"]["default/b_wait412"]["tasks"]["0"]["state"], "RUNNING")
        self.assertEqual(sum(1 for c in self._read_calls() if c[0] == "new"), 2)

    def test_http_412_with_zero_sessions_still_counts_attempts(self):
        with open(self.mock_state, "w", encoding="utf-8") as f:
            json.dump(
                {
                    "sessions": [],
                    "new_responses": {"L4": {"rc": 1, "stderr": "HTTP 412 Precondition Failed"}},
                },
                f,
            )
        _write_mock_colab(self.mock_bin, self.mock_log, self.mock_state)
        self._submit_script_batch("b_412_zero", "L4", [])
        self.relay.run_cycle(force_refresh=True)
        rs = relay_mod.read_json(self.relay.runtime_state_path, {})
        b = rs["batches"]["default/b_412_zero"]
        self.assertEqual(b["state"], "QUEUED")
        self.assertEqual(b["tasks"]["0"]["launch_attempts"], 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
