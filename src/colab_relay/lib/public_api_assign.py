#!/usr/bin/env python3
"""Async Google Colab Public API helper for colab-relay.

Runs inside google-colab-cli's virtualenv so site-packages are never modified.
Uses https://colaboratory.googleapis.com/v1beta/runtimes (long-running operation
with :wait polling) instead of the CLI's synchronous 30s-capped POST /tun/m/assign,
and registers the resulting VM in colab-cli's StateStore so existing `colab`
commands (upload/exec/download/rm/stop) work unchanged.

Output protocol: single machine-parseable line prefixed with CR_PUBLIC_CHECK:,
CR_PUBLIC_ASSIGN:, CR_PUBLIC_DELETE:, CR_ADOPT:, or CR_WARMUP:. All OAuth,
XSRF, and proxy tokens are redacted.
"""
import argparse
import json
import os
import re
import signal
import sys
import time
import uuid

from colab_cli.auth import AuthProvider
from colab_cli.client import Accelerator, Shape, Variant
from colab_cli.common import setup_logging, state
from colab_cli.state import SessionState

PUB_BASE = "https://colaboratory.googleapis.com"
DEFAULT_TIMEOUT_S = 240


def _sanitize_text(text):
    if not text:
        return ""
    s = str(text)
    s = re.sub(r"ya29\.[A-Za-z0-9._-]+", "REDACTED", s)
    s = re.sub(r"(?i)(bearer\s+)[A-Za-z0-9._~+/=-]{8,}", r"\1REDACTED", s)
    s = re.sub(r"(?i)(colab-runtime-proxy-token=)[^&\s\"']+", r"\1REDACTED", s)
    return " ".join(s.split())[:400]


def _extract_reason(error_obj, status_code=None):
    if isinstance(error_obj, dict):
        for detail in error_obj.get("details") or []:
            if isinstance(detail, dict) and detail.get("reason"):
                return str(detail["reason"])
        if error_obj.get("status"):
            return str(error_obj["status"])
        if error_obj.get("code") is not None:
            return f"CODE_{error_obj['code']}"
    if status_code is not None:
        return f"HTTP_{status_code}"
    return "UNKNOWN"


class ApiRefused(Exception):
    def __init__(self, reason, message, rc=4, status_code=None):
        super().__init__(message)
        self.reason = reason
        self.message = _sanitize_text(message)
        self.rc = rc
        self.status_code = status_code


def _pub_call(session, project_id, method, path, timeout=60, **kw):
    headers = {"Accept": "application/json", "X-Goog-User-Project": project_id}
    headers.update(kw.pop("headers", {}) or {})
    r = session.request(method, PUB_BASE + path, headers=headers, timeout=timeout, **kw)
    try:
        body = r.json() if r.text and r.text.strip() else {}
    except ValueError:
        body = {}
    if r.status_code >= 400:
        err = body.get("error") if isinstance(body, dict) else {}
        reason = _extract_reason(err, r.status_code)
        msg = (err or {}).get("message") if isinstance(err, dict) else r.text
        rc = 5 if r.status_code in (401, 403) else 4
        raise ApiRefused(reason, msg or f"HTTP {r.status_code}", rc=rc, status_code=r.status_code)
    return body


def _eligible_specs(session, project_id):
    resp = _pub_call(session, project_id, "GET", "/v1beta/runtimespecs", timeout=30)
    return [s["key"] for s in (resp.get("runtimeSpecs") or []) if s.get("eligible") and isinstance(s.get("key"), dict)]


def _select_spec(specs, variant, accelerator, high_mem):
    v_map = {
        "DEFAULT": "VARIANT_CPU",
        "CPU": "VARIANT_CPU",
        "GPU": "VARIANT_GPU",
        "TPU": "VARIANT_TPU",
    }
    want_var = v_map.get(variant.upper(), "VARIANT_CPU")
    want_acc = "NONE" if accelerator.upper() in ("CPU", "NONE", "") else accelerator.upper()
    want_shape = "SHAPE_HIGHMEM" if high_mem else "SHAPE_STANDARD"

    matches = [s for s in specs if s.get("variant") == want_var and s.get("accelerator") == want_acc]
    if not matches:
        raise ApiRefused("NOT_ELIGIBLE", f"Account has no eligible runtimeSpec for {variant}/{accelerator}")
    # Prefer requested shape; fall back to the single available shape (e.g. L4/G4/V5E1/V6E1).
    return next((s for s in matches if s.get("shape") == want_shape), matches[0])


def _register_from_url(session_name, conn_info, runtime_id, fallback_acc, fallback_var, fallback_shape):
    conn_url = (conn_info.get("url") or "").rstrip("/")
    for attempt in range(5):
        try:
            listed = state.client.list_assignments()
        except Exception:
            listed = []
        for a in listed:
            p = a.runtime_proxy_info
            if conn_url and p.url.rstrip("/") == conn_url:
                state.store.add(
                    SessionState(
                        name=session_name,
                        token=p.token,
                        url=p.url,
                        endpoint=a.endpoint,
                        token_expires_at=p.expires_at(),
                        variant=a.variant.name,
                        accelerator=a.accelerator.value,
                        machine_shape=a.machine_shape.name,
                    )
                )
                return a.endpoint, a.accelerator.value, a.machine_shape.name
        if attempt < 4:
            time.sleep(min(4, 1 + attempt))

    # Fallback if connectionInfo carried an explicit endpoint ID directly
    conn_ep = conn_info.get("endpoint") or ""
    if conn_ep and conn_info.get("token") and conn_url:
        from datetime import datetime, timedelta, timezone

        try:
            exp = datetime.fromisoformat(conn_info["expireTime"].replace("Z", "+00:00"))
        except Exception:
            exp = datetime.now(timezone.utc) + timedelta(seconds=3600)
        state.store.add(
            SessionState(
                name=session_name,
                token=conn_info["token"],
                url=conn_url,
                endpoint=conn_ep,
                token_expires_at=exp,
                variant=fallback_var,
                accelerator=fallback_acc,
                machine_shape=fallback_shape,
            )
        )
        return conn_ep, fallback_acc, fallback_shape

    raise ApiRefused("NOT_LISTED", f"Runtime {runtime_id} started but did not appear in /tun/m/assignments")


def _configure_state(config_path, auth_mode):
    state.config_path = config_path
    state.auth_provider = AuthProvider(auth_mode.lower())
    setup_logging(False)


def cmd_check(args):
    _configure_state(args.config, args.auth)
    try:
        specs = _eligible_specs(state.client.session, args.project)
        print("CR_PUBLIC_CHECK:" + json.dumps({"ok": True, "project": args.project, "eligible_specs": specs}))
        return 0
    except ApiRefused as e:
        print("CR_PUBLIC_CHECK:" + json.dumps({"ok": False, "reason": e.reason, "message": e.message}))
        return e.rc
    except Exception as e:
        print("CR_PUBLIC_CHECK:" + json.dumps({"ok": False, "reason": "ERROR", "message": _sanitize_text(e)}))
        return 1


def cmd_create(args):
    _configure_state(args.config, args.auth)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    signal.signal(signal.SIGINT, lambda *_: sys.exit(130))

    session = state.client.session
    t0 = time.monotonic()
    runtime_id = f"cr-{re.sub(r'[^a-z0-9-]', '-', args.session.lower())[:36].strip('-')}-{uuid.uuid4().hex[:6]}"
    done_ok = False
    created_attempted = False

    try:
        specs = _eligible_specs(session, args.project)
        spec = _select_spec(specs, args.variant, args.accelerator, args.high_mem)
        created_attempted = True

        # Exactly ONE creation POST per invocation (never loop POST /v1beta/runtimes).
        op = _pub_call(
            session,
            args.project,
            "POST",
            "/v1beta/runtimes",
            params={"runtimeId": runtime_id, "requestId": str(uuid.uuid4())},
            json={"runtimeSpec": spec},
            timeout=60,
        )
        op_name = op.get("name") or ""
        deadline = t0 + max(30, args.timeout)
        poll_failures = 0

        while not op.get("done"):
            if time.monotonic() > deadline:
                raise ApiRefused("TIMED_OUT", f"Timed out after {args.timeout}s waiting for {op_name}")
            if not op_name:
                raise ApiRefused("INVALID_OP", "Missing operation name from POST /v1beta/runtimes")
            try:
                op = _pub_call(session, args.project, "GET", f"/v1beta/{op_name}:wait", params={"timeout": "30s"}, timeout=45)
                poll_failures = 0
            except ApiRefused as e:
                poll_failures += 1
                if poll_failures >= 5 or e.rc == 5:
                    raise
                time.sleep(5)
            except Exception as e:
                poll_failures += 1
                if poll_failures >= 5:
                    raise ApiRefused("POLL_ERROR", f"Operation poll failed: {e}")
                time.sleep(5)

        if op.get("error"):
            err = op["error"]
            reason = _extract_reason(err)
            msg = err.get("message", "") if isinstance(err, dict) else str(err)
            raise ApiRefused(reason, msg)

        resp = op.get("response") or {}
        conn_info = resp.get("connectionInfo") or {}
        if not conn_info.get("url"):
            raise ApiRefused("NO_CONNECTION_INFO", "Completed operation missing response.connectionInfo.url")

        fb_shape = "HIGH_RAM" if spec.get("shape") == "SHAPE_HIGHMEM" else "STANDARD"
        fb_acc = spec.get("accelerator", "NONE")
        fb_var = args.variant.upper()
        endpoint, reg_acc, reg_shape = _register_from_url(args.session, conn_info, runtime_id, fb_acc, fb_var, fb_shape)
        done_ok = True
        elapsed_s = round(time.monotonic() - t0, 2)
        print(
            "CR_PUBLIC_ASSIGN:"
            + json.dumps(
                {
                    "ok": True,
                    "session": args.session,
                    "endpoint": endpoint,
                    "runtime_id": runtime_id,
                    "accelerator": reg_acc,
                    "machine_shape": reg_shape,
                    "elapsed_s": elapsed_s,
                }
            )
        )
        return 0
    except ApiRefused as e:
        elapsed_s = round(time.monotonic() - t0, 2)
        print(
            "CR_PUBLIC_ASSIGN:"
            + json.dumps(
                {
                    "ok": False,
                    "reason": e.reason,
                    "message": e.message,
                    "runtime_id": runtime_id,
                    "elapsed_s": elapsed_s,
                }
            )
        )
        return e.rc
    except Exception as e:
        elapsed_s = round(time.monotonic() - t0, 2)
        print(
            "CR_PUBLIC_ASSIGN:"
            + json.dumps(
                {
                    "ok": False,
                    "reason": type(e).__name__,
                    "message": _sanitize_text(e),
                    "runtime_id": runtime_id,
                    "elapsed_s": elapsed_s,
                }
            )
        )
        return 1
    finally:
        if created_attempted and not done_ok:
            try:
                _pub_call(
                    session,
                    args.project,
                    "DELETE",
                    f"/v1beta/runtimes/{runtime_id}",
                    params={"allowMissing": "true"},
                    timeout=30,
                )
            except Exception:
                pass


def cmd_delete(args):
    _configure_state(args.config, args.auth)
    try:
        _pub_call(
            state.client.session,
            args.project,
            "DELETE",
            f"/v1beta/runtimes/{args.runtime_id}",
            params={"allowMissing": "true"},
            timeout=30,
        )
        print("CR_PUBLIC_DELETE:" + json.dumps({"ok": True, "runtime_id": args.runtime_id}))
        return 0
    except ApiRefused as e:
        if e.status_code == 404:
            print("CR_PUBLIC_DELETE:" + json.dumps({"ok": True, "runtime_id": args.runtime_id, "missing": True}))
            return 0
        print("CR_PUBLIC_DELETE:" + json.dumps({"ok": False, "reason": e.reason, "message": e.message}))
        return e.rc
    except Exception as e:
        print("CR_PUBLIC_DELETE:" + json.dumps({"ok": False, "reason": "ERROR", "message": _sanitize_text(e)}))
        return 1


def cmd_adopt(args):
    """Issue #398 recovery: adopt a newly provisioned runtime if POST /tun/m/assign returned 503/timeout."""
    _configure_state(args.config, args.auth)
    excluded = {x.strip() for x in (args.exclude_endpoints or "").split(",") if x.strip()}
    want_acc = "NONE" if args.accelerator.upper() in ("CPU", "NONE", "") else args.accelerator.upper()
    try:
        listed = state.client.list_assignments()
    except Exception as e:
        print("CR_ADOPT:" + json.dumps({"ok": False, "reason": "LIST_FAILED", "message": _sanitize_text(e)}))
        return 1

    matches = [
        a
        for a in listed
        if a.endpoint not in excluded and a.accelerator.value.upper() == want_acc
    ]
    if len(matches) != 1:
        print("CR_ADOPT:" + json.dumps({"ok": False, "match_count": len(matches)}))
        return 1

    match = matches[0]
    p = match.runtime_proxy_info
    state.store.add(
        SessionState(
            name=args.session,
            token=p.token,
            url=p.url,
            endpoint=match.endpoint,
            token_expires_at=p.expires_at(),
            variant=match.variant.name,
            accelerator=match.accelerator.value,
            machine_shape=match.machine_shape.name,
        )
    )
    print(
        "CR_ADOPT:"
        + json.dumps(
            {
                "ok": True,
                "session": args.session,
                "endpoint": match.endpoint,
                "accelerator": match.accelerator.value,
                "machine_shape": match.machine_shape.name,
            }
        )
    )
    return 0


def cmd_warmup(args):
    """Pre-warm a Colab kernel with a bounded WebSocket handshake timeout and exit cleanly.

    Works around jupyter_kernel_client's 10s default REQUEST_TIMEOUT and non-daemon
    _run_websocket thread leak when `colab exec` hits a slow kernel startup (>10s).
    """
    ws_timeout = max(15, int(args.ws_timeout))
    os.environ["REQUEST_TIMEOUT"] = str(ws_timeout)
    from colab_cli.runtime import ColabRuntime

    _configure_state(args.config, args.auth)
    t0 = time.monotonic()
    phase = "connect"
    connect_s = None
    exec_s = None
    kernel_id = None
    ok = False
    err_msg = ""
    runtime = None
    rc = 1

    try:
        s = state.get_session(args.session)
        if args.reset_kernel:
            s.kernel_id = None
            s.session_id = None
            state.store.add(s)

        def on_started(kid):
            s.kernel_id = kid
            state.store.add(s)

        def on_sess_started(sid):
            s.session_id = sid
            state.store.add(s)

        runtime = ColabRuntime(
            s.url,
            s.token,
            kernel_id=s.kernel_id,
            session_id=s.session_id,
            on_kernel_started=on_started,
            on_session_started=on_sess_started,
        )
        kc = runtime.kernel_client
        connect_s = round(time.monotonic() - t0, 2)
        kernel_id = runtime.kernel_id or getattr(kc, "id", None)
        if not kc._manager.client.connection_ready.is_set():
            raise TimeoutError(f"WebSocket handshake did not become ready within {ws_timeout}s")

        phase = "probe"
        t_exec = time.monotonic()
        outputs = runtime.execute_code("print('CR_KERNEL_READY')", timeout=float(args.exec_timeout))
        exec_s = round(time.monotonic() - t_exec, 2)
        stream_txt = "".join(o.get("text", "") for o in outputs if o.get("output_type") == "stream")
        if "CR_KERNEL_READY" not in stream_txt:
            err_outputs = [
                f"{o.get('ename', 'Error')}: {o.get('evalue', '')}"
                for o in outputs
                if o.get("output_type") == "error"
            ]
            raise RuntimeError(
                "Probe did not emit CR_KERNEL_READY"
                + (f" ({'; '.join(err_outputs)})" if err_outputs else "")
            )

        if runtime.kernel_id:
            s.kernel_id = runtime.kernel_id
        if runtime.session_id:
            s.session_id = runtime.session_id
        state.store.add(s)
        kernel_id = s.kernel_id
        phase = "done"
        ok = True
        rc = 0
    except Exception as e:
        err_msg = _sanitize_text(e)
        rc = 1
    finally:
        if runtime is not None:
            try:
                runtime.stop()
            except Exception:
                pass
        payload = {
            "ok": ok,
            "session": args.session,
            "phase": phase,
            "kernel_id": kernel_id,
            "connect_s": connect_s,
            "exec_s": exec_s,
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        if err_msg:
            payload["error"] = err_msg
        print("CR_WARMUP:" + json.dumps(payload))
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(rc)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pc = sub.add_parser("check")
    pc.add_argument("--config", required=True)
    pc.add_argument("--auth", default="oauth2")
    pc.add_argument("--project", required=True)

    pcr = sub.add_parser("create")
    pcr.add_argument("--config", required=True)
    pcr.add_argument("--auth", default="oauth2")
    pcr.add_argument("--project", required=True)
    pcr.add_argument("--session", required=True)
    pcr.add_argument("--variant", required=True)
    pcr.add_argument("--accelerator", required=True)
    pcr.add_argument("--high-mem", action="store_true")
    pcr.add_argument("--timeout", type=int, default=DEFAULT_TIMEOUT_S)

    pd = sub.add_parser("delete")
    pd.add_argument("--config", required=True)
    pd.add_argument("--auth", default="oauth2")
    pd.add_argument("--project", required=True)
    pd.add_argument("--runtime-id", required=True)

    pa = sub.add_parser("adopt")
    pa.add_argument("--config", required=True)
    pa.add_argument("--auth", default="oauth2")
    pa.add_argument("--session", required=True)
    pa.add_argument("--accelerator", required=True)
    pa.add_argument("--exclude-endpoints", default="")

    pw = sub.add_parser("warmup")
    pw.add_argument("--config", required=True)
    pw.add_argument("--auth", default="oauth2")
    pw.add_argument("--session", required=True)
    pw.add_argument("--ws-timeout", type=int, default=90)
    pw.add_argument("--exec-timeout", type=int, default=30)
    pw.add_argument("--reset-kernel", action="store_true")

    args = p.parse_args()
    if args.cmd == "check":
        sys.exit(cmd_check(args))
    if args.cmd == "create":
        sys.exit(cmd_create(args))
    if args.cmd == "delete":
        sys.exit(cmd_delete(args))
    if args.cmd == "adopt":
        sys.exit(cmd_adopt(args))
    if args.cmd == "warmup":
        cmd_warmup(args)


if __name__ == "__main__":
    main()
