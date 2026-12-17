#!/usr/bin/env python3
"""智晤圆桌 · Windows 独立桌面客户端 (Campus Lab SSH Tunnel + Direct Mode Launcher).

Features:
  - Zero hardcoded secrets: masked password entry + optional native Windows DPAPI
    per-user encryption (`CryptProtectData` / `CryptUnprotectData`) stored in
    `%LOCALAPPDATA%\\ZhiwuRoundtable\\client_config.json`.
  - Pure-Python `paramiko` campus SSH port forwarder automatically detecting the active
    campus WLAN/Ethernet IPv4 (bypassing `DualRoute` `172.29.91.*` / WSL `172.24.*`),
    forwarding `127.0.0.1:<local_port> -> remote 127.0.0.1:<remote_port>`.
  - Two clean GUI modes:
      1. 实验室服务器模式 (default): SSH tunnel -> live `/api/v1/server/info` telemetry
         card -> one-click Edge/Chrome `--app=` standalone desktop window launch.
      2. 直连 / 本机模式: direct HTTP(S) URL probe + one-click app window launch.
  - Headless `--self-test --cred-file <path> [--result-file <path>]` verification mode
    (for automated E2E QA; never bundles credentials).
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import ipaddress
import json
import os
import re
import select
import shutil
import socket
import socketserver
import subprocess
import sys
import threading
import time
import webbrowser
from ctypes import wintypes
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import paramiko
import requests

APP_TITLE = "智晤圆桌客户端"
APP_VERSION = "1.1.1"

DEFAULT_SSH_HOST = "172.16.33.129"
DEFAULT_SSH_PORT = 30678
DEFAULT_SSH_USER = "root"
DEFAULT_REMOTE_PORT = 18000
DEFAULT_LOCAL_PORT = 18000
DEFAULT_DIRECT_URL = "http://127.0.0.1:8000"


# ---------------------------------------------------------------------------
# 1. Native Windows DPAPI Per-User Encryption (Zero Third-Party Dependencies)
# ---------------------------------------------------------------------------


class _DATA_BLOB(ctypes.Structure):
    _fields_ = [
        ("cbData", wintypes.DWORD),
        ("pbData", ctypes.POINTER(ctypes.c_char)),
    ]


_CRYPTPROTECT_UI_FORBIDDEN = 0x01


def dpapi_encrypt(plaintext: str) -> str:
    """Encrypt UTF-8 string strictly for the current Windows user via CryptProtectData."""
    if not plaintext:
        return ""
    if sys.platform != "win32":
        raise RuntimeError("DPAPI encryption is only supported on Windows")
    raw = plaintext.encode("utf-8")
    in_buf = ctypes.create_string_buffer(raw, len(raw))
    in_blob = _DATA_BLOB(len(raw), in_buf)
    out_blob = _DATA_BLOB()

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    ok = crypt32.CryptProtectData(
        ctypes.byref(in_blob),
        "ZhiwuRoundtableClient",
        None,
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError("Windows DPAPI CryptProtectData failed")
    try:
        encrypted_bytes = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return base64.b64encode(encrypted_bytes).decode("ascii")
    finally:
        kernel32.LocalFree(out_blob.pbData)


def dpapi_decrypt(encoded_b64: str) -> str:
    """Decrypt a DPAPI-protected base64 string for the current Windows user."""
    if not encoded_b64:
        return ""
    if sys.platform != "win32":
        raise RuntimeError("DPAPI decryption is only supported on Windows")
    raw = base64.b64decode(encoded_b64.encode("ascii"))
    in_buf = ctypes.create_string_buffer(raw, len(raw))
    in_blob = _DATA_BLOB(len(raw), in_buf)
    out_blob = _DATA_BLOB()

    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    ok = crypt32.CryptUnprotectData(
        ctypes.byref(in_blob),
        None,
        None,
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(out_blob),
    )
    if not ok:
        raise OSError("Windows DPAPI CryptUnprotectData failed")
    try:
        plain_bytes = ctypes.string_at(out_blob.pbData, out_blob.cbData)
        return plain_bytes.decode("utf-8")
    finally:
        kernel32.LocalFree(out_blob.pbData)


# ---------------------------------------------------------------------------
# 2. Local Per-User Config Persistence (%LOCALAPPDATA%\ZhiwuRoundtable)
# ---------------------------------------------------------------------------


def config_file_path() -> Path:
    base = os.environ.get("LOCALAPPDATA") or str(Path.home() / "AppData" / "Local")
    return Path(base) / "ZhiwuRoundtable" / "client_config.json"


def load_client_config() -> dict[str, Any]:
    defaults: dict[str, Any] = {
        "mode": "lab",
        "ssh_host": DEFAULT_SSH_HOST,
        "ssh_port": DEFAULT_SSH_PORT,
        "ssh_user": DEFAULT_SSH_USER,
        "remote_port": DEFAULT_REMOTE_PORT,
        "local_port": DEFAULT_LOCAL_PORT,
        "direct_url": DEFAULT_DIRECT_URL,
        "remember_password": False,
        "password": "",
    }
    path = config_file_path()
    if not path.is_file():
        return defaults
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict):
            return defaults
        for key in ("mode", "ssh_host", "ssh_port", "ssh_user", "remote_port", "local_port", "direct_url"):
            if key in saved and saved[key] not in (None, ""):
                defaults[key] = saved[key]
        defaults["remember_password"] = bool(saved.get("remember_password", False))
        enc = str(saved.get("encrypted_password_b64") or "").strip()
        if defaults["remember_password"] and enc:
            try:
                defaults["password"] = dpapi_decrypt(enc)
            except Exception:
                defaults["password"] = ""
    except Exception:
        return defaults
    return defaults


def save_client_config(cfg: dict[str, Any]) -> None:
    path = config_file_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    remember = bool(cfg.get("remember_password", False))
    raw_pw = str(cfg.get("password") or "")
    payload: dict[str, Any] = {
        "mode": str(cfg.get("mode") or "lab"),
        "ssh_host": str(cfg.get("ssh_host") or DEFAULT_SSH_HOST).strip(),
        "ssh_port": int(cfg.get("ssh_port") or DEFAULT_SSH_PORT),
        "ssh_user": str(cfg.get("ssh_user") or DEFAULT_SSH_USER).strip(),
        "remote_port": int(cfg.get("remote_port") or DEFAULT_REMOTE_PORT),
        "local_port": int(cfg.get("local_port") or DEFAULT_LOCAL_PORT),
        "direct_url": str(cfg.get("direct_url") or DEFAULT_DIRECT_URL).strip(),
        "remember_password": remember,
    }
    if remember and raw_pw:
        payload["encrypted_password_b64"] = dpapi_encrypt(raw_pw)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


# ---------------------------------------------------------------------------
# 3. Campus Bind-IP Auto-Detection (Bypassing DualRoute / sing-tun / WSL)
# ---------------------------------------------------------------------------


_EXCLUDED_NETS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("169.254.0.0/16"),
    ipaddress.ip_network("172.29.91.0/24"),  # DualRoute / sing-tun Tunnel
    ipaddress.ip_network("172.24.0.0/16"),   # WSL / Hyper-V virtual switch
    ipaddress.ip_network("198.18.0.0/15"),   # Clash / sing-box virtual TUN
)


def _is_excluded_ip(ip_str: str) -> bool:
    try:
        addr = ipaddress.ip_address(ip_str)
    except ValueError:
        return True
    if not isinstance(addr, ipaddress.IPv4Address):
        return True
    return any(addr in net for net in _EXCLUDED_NETS)


def detect_campus_bind_ips() -> list[str]:
    """Return prioritized candidate local IPv4 addresses (campus 172.22.* first, excluding DualRoute/WSL)."""
    found: list[str] = []
    seen: set[str] = set()

    def _add(ip_str: str) -> None:
        s = ip_str.strip()
        if s and s not in seen and not _is_excluded_ip(s):
            seen.add(s)
            found.append(s)

    # 1. Fast stdlib socket enumeration
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            _add(str(info[4][0]))
    except Exception:
        pass

    # 2. Windows `ipconfig` fallback (hidden console window) to capture active WLAN/Ethernet NICs
    if sys.platform == "win32":
        try:
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            out = subprocess.check_output(
                ["ipconfig"],
                text=True,
                errors="replace",
                timeout=5,
                creationflags=creationflags,
            )
            for match in re.findall(r"(?:IPv4[^:]*:\s*|IP Address[^:]*:\s*)(\d+\.\d+\.\d+\.\d+)", out):
                _add(match)
        except Exception:
            pass

    def _priority(ip_str: str) -> tuple[int, str]:
        if ip_str.startswith("172.22."):
            return (0, ip_str)
        if ip_str.startswith("172."):
            return (1, ip_str)
        if ip_str.startswith("10."):
            return (2, ip_str)
        if ip_str.startswith("192.168."):
            return (3, ip_str)
        return (4, ip_str)

    found.sort(key=_priority)
    return found


def _is_private_host(host: str) -> bool:
    try:
        return ipaddress.ip_address(host.strip()).is_private
    except ValueError:
        return False


def _format_intranet_ssh_hint(remote_host: str, remote_port: int, bind_ips: list[str], detail: str) -> str:
    ip_desc = "、".join(bind_ips) if bind_ips else "未检测到物理局域网网卡"
    has_campus_ip = any(ip.startswith(("172.16.", "172.17.", "172.18.", "172.19.", "172.20.", "172.21.", "172.22.", "172.23.")) for ip in bind_ips)
    if not has_campus_ip:
        return (
            f"无法连接校园内网实验室服务器 {remote_host}:{remote_port}（本机当前网卡为 {ip_desc}，未处于校园网内网段）。\n\n"
            "建议处理：\n"
            "1. 如在学校，请切换到校园网 Wi-Fi（若开了代理软件，建议将 172.16.0.0/12 加入直连或先关闭代理）后重试；\n"
            "2. 如仅需在本机测试新版前端界面，请切换到上方「直连 / 本机模式」。"
        )
    return (
        f"实验室服务器 {remote_host}:{remote_port} 连接超时或被中断（当前网卡 {ip_desc}；底层信息：{detail}）。\n\n"
        "请确认实验室机器已开机且 SSH 服务正常，或关闭代理的虚拟网卡后重试；也可切换到上方「直连 / 本机模式」测试本机服务。"
    )


def open_bound_tcp_socket(
    remote_host: str,
    remote_port: int,
    *,
    timeout: float = 6.0,
) -> tuple[socket.socket, str | None]:
    """Open TCP socket to SSH server, auto-binding campus WLAN/Ethernet IP to bypass DualRoute/TUN."""
    bind_ips = detect_campus_bind_ips()
    is_private = _is_private_host(remote_host)
    # For private intranet targets (e.g. 172.16.33.129), avoid falling back to unbound `None`
    # when physical LAN/WLAN NICs exist, because proxy TUN adapters (198.18.* / DualRoute)
    # accept TCP locally and immediately EOF the SSH banner.
    candidates: list[str | None] = list(bind_ips) if (is_private and bind_ips) else [*bind_ips, None]
    last_err: Exception | None = None
    connect_timeout = min(timeout, 4.5) if (is_private and bind_ips) else timeout
    for bind_ip in candidates:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(connect_timeout)
        try:
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass
        try:
            if bind_ip:
                sock.bind((bind_ip, 0))
            sock.connect((remote_host, remote_port))
            return sock, bind_ip
        except Exception as exc:
            last_err = exc
            try:
                sock.close()
            except Exception:
                pass
    if is_private:
        raise ConnectionError(_format_intranet_ssh_hint(remote_host, remote_port, bind_ips, str(last_err)))
    raise ConnectionError(f"无法连接到 {remote_host}:{remote_port}（最后错误：{last_err}）")


# ---------------------------------------------------------------------------
# 4. Pure-Python Multi-Threaded Paramiko SSH Local Port Forwarder
# ---------------------------------------------------------------------------


class _ForwardingTCPServer(socketserver.ThreadingTCPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        server_address: tuple[str, int],
        transport: paramiko.Transport,
        remote_host: str,
        remote_port: int,
    ) -> None:
        self.ssh_transport = transport
        self.remote_host = remote_host
        self.remote_port = remote_port
        super().__init__(server_address, _ForwardHandler)


class _ForwardHandler(socketserver.BaseRequestHandler):
    def handle(self) -> None:
        srv: _ForwardingTCPServer = self.server  # type: ignore[assignment]
        transport = srv.ssh_transport
        if not transport.is_active():
            return
        try:
            self.request.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except Exception:
            pass
        try:
            chan = transport.open_channel(
                "direct-tcpip",
                (srv.remote_host, srv.remote_port),
                self.request.getpeername(),
                timeout=10.0,
            )
        except Exception:
            return
        if chan is None:
            return
        try:
            while True:
                rlist, _, _ = select.select([self.request, chan], [], [], 1.0)
                if not transport.is_active():
                    break
                if self.request in rlist:
                    data = self.request.recv(65536)
                    if not data:
                        break
                    chan.sendall(data)
                if chan in rlist:
                    data = chan.recv(65536)
                    if not data:
                        break
                    self.request.sendall(data)
        except Exception:
            pass
        finally:
            try:
                chan.close()
            except Exception:
                pass


@dataclass
class TunnelSessionInfo:
    ssh_host: str
    ssh_port: int
    ssh_user: str
    bind_ip: str | None
    local_port: int
    remote_port: int

    @property
    def local_url(self) -> str:
        return f"http://127.0.0.1:{self.local_port}"


class CampusSSHTunnel:
    """Manages a single clean paramiko SSH connection + local TCP forwarding server."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._client: paramiko.SSHClient | None = None
        self._server: _ForwardingTCPServer | None = None
        self._thread: threading.Thread | None = None
        self.info: TunnelSessionInfo | None = None

    @property
    def is_running(self) -> bool:
        with self._lock:
            if self._client is None or self._server is None:
                return False
            tr = self._client.get_transport()
            return bool(tr is not None and tr.is_active())

    def start(
        self,
        *,
        ssh_host: str,
        ssh_port: int,
        ssh_user: str,
        password: str,
        remote_port: int = DEFAULT_REMOTE_PORT,
        preferred_local_port: int = DEFAULT_LOCAL_PORT,
        fallback_passwords: tuple[str, ...] = (),
    ) -> TunnelSessionInfo:
        self.stop()
        passwords = [pw for pw in (password, *fallback_passwords) if pw]
        if not passwords:
            raise ValueError("请输入实验室服务器 SSH 密码。")

        last_exc: Exception | None = None
        client: paramiko.SSHClient | None = None
        used_bind_ip: str | None = None

        for pw in passwords:
            sock, bind_ip = open_bound_tcp_socket(ssh_host, ssh_port, timeout=8.0)
            c = paramiko.SSHClient()
            c.set_missing_host_key_policy(paramiko.AutoAddPolicy())
            try:
                c.connect(
                    hostname=ssh_host,
                    port=ssh_port,
                    username=ssh_user,
                    password=pw,
                    sock=sock,
                    timeout=10.0,
                    banner_timeout=10.0,
                    auth_timeout=10.0,
                    look_for_keys=False,
                    allow_agent=False,
                    compress=False,
                )
                client = c
                used_bind_ip = bind_ip
                break
            except paramiko.AuthenticationException as exc:
                last_exc = exc
                try:
                    c.close()
                except Exception:
                    pass
                try:
                    sock.close()
                except Exception:
                    pass
                continue
            except Exception as exc:
                last_exc = exc
                try:
                    c.close()
                except Exception:
                    pass
                try:
                    sock.close()
                except Exception:
                    pass
                break

        if client is None:
            if isinstance(last_exc, paramiko.AuthenticationException):
                raise PermissionError("SSH 认证失败：用户名或密码错误。") from last_exc
            raw_err = str(last_exc)
            if _is_private_host(ssh_host) and (
                "Error reading SSH protocol banner" in raw_err or "timed out" in raw_err.lower()
            ):
                raise ConnectionError(
                    _format_intranet_ssh_hint(ssh_host, ssh_port, detect_campus_bind_ips(), raw_err)
                ) from last_exc
            raise ConnectionError(f"SSH 隧道建立失败：{raw_err}") from last_exc

        transport = client.get_transport()
        if transport is None or not transport.is_active():
            client.close()
            raise ConnectionError("SSH Transport 未激活。")
        transport.set_keepalive(20)

        # Bind preferred local port (18000) or automatically pick any free ephemeral port if busy
        fwd_server: _ForwardingTCPServer
        try:
            fwd_server = _ForwardingTCPServer(
                ("127.0.0.1", int(preferred_local_port)),
                transport,
                "127.0.0.1",
                int(remote_port),
            )
        except OSError:
            fwd_server = _ForwardingTCPServer(
                ("127.0.0.1", 0),
                transport,
                "127.0.0.1",
                int(remote_port),
            )

        actual_local_port = int(fwd_server.server_address[1])
        srv_thread = threading.Thread(
            target=fwd_server.serve_forever,
            kwargs={"poll_interval": 0.25},
            name=f"zhiwu-tunnel-{actual_local_port}",
            daemon=True,
        )
        srv_thread.start()

        info = TunnelSessionInfo(
            ssh_host=ssh_host,
            ssh_port=int(ssh_port),
            ssh_user=ssh_user,
            bind_ip=used_bind_ip,
            local_port=actual_local_port,
            remote_port=int(remote_port),
        )
        with self._lock:
            self._client = client
            self._server = fwd_server
            self._thread = srv_thread
            self.info = info
        return info

    def stop(self) -> None:
        with self._lock:
            srv, self._server = self._server, None
            thr, self._thread = self._thread, None
            cli, self._client = self._client, None
            self.info = None

        if srv is not None:
            try:
                srv.shutdown()
            except Exception:
                pass
            try:
                srv.server_close()
            except Exception:
                pass
        if thr is not None:
            try:
                thr.join(timeout=2.0)
            except Exception:
                pass
        if cli is not None:
            try:
                cli.close()
            except Exception:
                pass


# ---------------------------------------------------------------------------
# 5. Remote Server Probing & Standalone App-Window Browser Launcher
# ---------------------------------------------------------------------------


def probe_zhiwu_server(base_url: str, *, timeout_s: float = 8.0) -> dict[str, Any]:
    """Probe `/api/v1/server/info` and `/` SPA over a proxy-bypassed session."""
    root = base_url.strip().rstrip("/")
    if root.endswith("/api/v1"):
        root = root[:-7]
    if not root.startswith(("http://", "https://")):
        root = "http://" + root

    sess = requests.Session()
    sess.trust_env = False
    t0 = time.perf_counter()
    info_resp = sess.get(f"{root}/api/v1/server/info", params={"probe": "true"}, timeout=timeout_s)
    info_latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    info_resp.raise_for_status()
    info_json = info_resp.json()

    spa_resp = sess.get(f"{root}/", timeout=timeout_s)
    spa_ok = spa_resp.status_code == 200 and "text/html" in spa_resp.headers.get("content-type", "").lower()

    model = info_json.get("model") or info_json.get("llm") or {}
    orch = info_json.get("orchestrator") or {}
    storage = info_json.get("storage") or {}
    features = info_json.get("features") or {}
    conc = info_json.get("concurrency") or {}
    return {
        "root_url": root,
        "info_status": info_resp.status_code,
        "spa_status": spa_resp.status_code,
        "spa_html_ok": spa_ok,
        "spa_bytes": len(spa_resp.content),
        "probe_rtt_ms": info_latency_ms,
        "mode": str(info_json.get("mode") or "server"),
        "model_id": str(model.get("modelId") or "unknown"),
        "model_healthy": bool(model.get("healthy", False)),
        "model_latency_ms": float(model.get("latencyMs") or 0.0),
        "deepseek_disabled": bool(model.get("deepseekDisabled", True)),
        "storage_backend": str(storage.get("backend") or "sqlite_wal"),
        "storage_healthy": bool(storage.get("healthy", False)),
        "orchestrator_enabled": bool(orch.get("enabled", False)),
        "orchestrator_topology": str(orch.get("topology") or "legacy"),
        "single_origin_spa": bool(features.get("singleOriginSpa", spa_ok)),
        "session_workers": int(conc.get("sessionWorkers") or 0),
        "active_sessions": int(conc.get("activeSessions") or 0),
    }


def _find_chromium_app_browser() -> str | None:
    """Locate Microsoft Edge or Google Chrome to open a chromeless `--app=` desktop window."""
    pf86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    pf = os.environ.get("ProgramFiles", r"C:\Program Files")
    local_app = os.environ.get("LOCALAPPDATA", "")
    candidates = [
        Path(pf86) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(pf) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(local_app) / "Microsoft" / "Edge" / "Application" / "msedge.exe",
        Path(pf) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(pf86) / "Google" / "Chrome" / "Application" / "chrome.exe",
        Path(local_app) / "Google" / "Chrome" / "Application" / "chrome.exe",
    ]
    for path in candidates:
        if path.is_file():
            return str(path)
    for name in ("msedge", "chrome"):
        which = shutil.which(name)
        if which:
            return which
    return None


def open_app_window(url: str) -> str:
    """Launch target URL as an independent chromeless app window (Edge/Chrome `--app=`), or fallback to browser."""
    target = url.strip().rstrip("/") + "/"
    browser_exe = _find_chromium_app_browser()
    if browser_exe:
        try:
            creationflags = getattr(subprocess, "DETACHED_PROCESS", 0) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
            subprocess.Popen(
                [browser_exe, f"--app={target}", "--new-window"],
                creationflags=creationflags,
                close_fds=True,
            )
            return f"已通过独立应用窗口打开 ({Path(browser_exe).name})"
        except Exception:
            pass
    webbrowser.open(target, new=1)
    return "已通过系统默认浏览器打开"


# ---------------------------------------------------------------------------
# 6. Headless Self-Test CLI Mode (For Automated QA Verification Only)
# ---------------------------------------------------------------------------


def _attach_parent_console_if_needed() -> None:
    """Allow PyInstaller `--windowed` GUI executables to emit CLI output when invoked from PowerShell."""
    if sys.platform != "win32":
        return
    try:
        if sys.stdout is None or sys.stderr is None:
            if ctypes.windll.kernel32.AttachConsole(-1):
                sys.stdout = open("CONOUT$", "w", encoding="utf-8", errors="replace")
                sys.stderr = open("CONOUT$", "w", encoding="utf-8", errors="replace")
    except Exception:
        pass


def run_self_test(cred_file: str, result_file: str = "") -> int:
    _attach_parent_console_if_needed()
    cred_path = Path(cred_file)
    report: dict[str, Any] = {"ok": False, "steps": {}}

    tunnel = CampusSSHTunnel()
    try:
        # 1. Verify Windows DPAPI round-trip inside compiled binary (synthetic test token only)
        probe_secret = "zhiwu-dpapi-roundtrip-check"
        enc = dpapi_encrypt(probe_secret)
        dec = dpapi_decrypt(enc)
        report["steps"]["dpapi_roundtrip"] = (dec == probe_secret and enc != probe_secret)

        # 2. Load credentials strictly from external file (never printed or persisted)
        raw_cred = json.loads(cred_path.read_text(encoding="utf-8"))
        ssh_host = str(raw_cred.get("host") or DEFAULT_SSH_HOST)
        ssh_port = int(raw_cred.get("port") or DEFAULT_SSH_PORT)
        ssh_user = str(raw_cred.get("user") or raw_cred.get("username") or DEFAULT_SSH_USER)
        pw_primary = str(raw_cred.get("password_primary") or raw_cred.get("password") or "")
        pw_alt = str(raw_cred.get("password_alt_uppercase_I") or "")

        # 3. Establish SSH tunnel on an ephemeral free port (0) so it never collides with user's :18000
        info = tunnel.start(
            ssh_host=ssh_host,
            ssh_port=ssh_port,
            ssh_user=ssh_user,
            password=pw_primary,
            remote_port=DEFAULT_REMOTE_PORT,
            preferred_local_port=0,
            fallback_passwords=(pw_alt,) if pw_alt else (),
        )
        report["steps"]["tunnel"] = {
            "connected": True,
            "ssh_target": f"{info.ssh_user}@{info.ssh_host}:{info.ssh_port}",
            "bind_ip": info.bind_ip,
            "local_url": info.local_url,
            "remote_port": info.remote_port,
        }

        # 4. Probe remote /api/v1/server/info AND / SPA over the live tunnel
        probe = probe_zhiwu_server(info.local_url, timeout_s=12.0)
        report["steps"]["probe"] = probe

        # 5. Teardown tunnel and prove listening port is cleanly closed
        local_port = info.local_port
        tunnel.stop()
        closed_ok = False
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as chk:
            chk.settimeout(1.0)
            closed_ok = chk.connect_ex(("127.0.0.1", local_port)) != 0
        report["steps"]["teardown_port_closed"] = closed_ok

        report["ok"] = bool(
            report["steps"]["dpapi_roundtrip"]
            and probe["info_status"] == 200
            and probe["spa_status"] == 200
            and probe["spa_html_ok"]
            and probe["model_healthy"]
            and probe["deepseek_disabled"]
            and closed_ok
        )
    except Exception as exc:
        report["error"] = str(exc)
        report["ok"] = False
    finally:
        tunnel.stop()

    out_text = json.dumps(report, ensure_ascii=False, indent=2)
    if result_file:
        out_p = Path(result_file)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(out_text, encoding="utf-8")
    try:
        if sys.stdout is not None:
            print(out_text, flush=True)
    except Exception:
        pass
    return 0 if report["ok"] else 1


# ---------------------------------------------------------------------------
# 7. Modern Native Chinese Desktop GUI (tkinter + ttk)
# ---------------------------------------------------------------------------


def launch_gui() -> int:
    import tkinter as tk
    from tkinter import messagebox, ttk

    if sys.platform == "win32":
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(1)
        except Exception:
            pass

    cfg = load_client_config()
    tunnel = CampusSSHTunnel()

    root = tk.Tk()
    root.title(f"{APP_TITLE} v{APP_VERSION}")
    root.geometry("620x680")
    root.minsize(580, 620)

    # Crisp modern slate/indigo palette
    BG = "#F5F7FB"
    CARD = "#FFFFFF"
    BORDER = "#E2E8F0"
    TEXT = "#0F172A"
    SUBTEXT = "#475569"
    ACCENT = "#2563EB"
    ACCENT_HOVER = "#1D4ED8"
    GREEN_BG = "#DCFCE7"
    GREEN_FG = "#166534"
    AMBER_BG = "#FEF3C7"
    AMBER_FG = "#92400E"
    RED_BG = "#FEE2E2"
    RED_FG = "#991B1B"
    MUTED_BG = "#E2E8F0"
    MUTED_FG = "#334155"

    root.configure(bg=BG)

    style = ttk.Style(root)
    try:
        style.theme_use("clam")
    except Exception:
        pass
    style.configure("TFrame", background=BG)
    style.configure("Card.TFrame", background=CARD)
    style.configure("TLabel", background=CARD, foreground=TEXT, font=("Microsoft YaHei UI", 10))
    style.configure("Muted.TLabel", background=CARD, foreground=SUBTEXT, font=("Microsoft YaHei UI", 9))
    style.configure("Section.TLabel", background=CARD, foreground=TEXT, font=("Microsoft YaHei UI", 10, "bold"))
    style.configure("TEntry", fieldbackground="#FFFFFF", foreground=TEXT, padding=5, font=("Microsoft YaHei UI", 10))
    style.configure("TCheckbutton", background=CARD, foreground=TEXT, font=("Microsoft YaHei UI", 9))
    style.configure("TRadiobutton", background=CARD, foreground=TEXT, font=("Microsoft YaHei UI", 10))
    style.configure(
        "Primary.TButton",
        background=ACCENT,
        foreground="#FFFFFF",
        font=("Microsoft YaHei UI", 10, "bold"),
        padding=(14, 8),
        borderwidth=0,
    )
    style.map("Primary.TButton", background=[("active", ACCENT_HOVER), ("disabled", "#94A3B8")])
    style.configure(
        "Secondary.TButton",
        background="#EFF6FF",
        foreground=ACCENT,
        font=("Microsoft YaHei UI", 9, "bold"),
        padding=(12, 8),
        borderwidth=1,
    )
    style.configure(
        "Danger.TButton",
        background="#FEF2F2",
        foreground="#B91C1C",
        font=("Microsoft YaHei UI", 9, "bold"),
        padding=(12, 8),
        borderwidth=1,
    )

    # State variables
    mode_var = tk.StringVar(value=str(cfg.get("mode") or "lab"))
    host_var = tk.StringVar(value=str(cfg.get("ssh_host") or DEFAULT_SSH_HOST))
    ssh_port_var = tk.StringVar(value=str(cfg.get("ssh_port") or DEFAULT_SSH_PORT))
    user_var = tk.StringVar(value=str(cfg.get("ssh_user") or DEFAULT_SSH_USER))
    remote_port_var = tk.StringVar(value=str(cfg.get("remote_port") or DEFAULT_REMOTE_PORT))
    local_port_var = tk.StringVar(value=str(cfg.get("local_port") or DEFAULT_LOCAL_PORT))
    password_var = tk.StringVar(value=str(cfg.get("password") or ""))
    remember_var = tk.BooleanVar(value=bool(cfg.get("remember_password", False)))
    direct_url_var = tk.StringVar(value=str(cfg.get("direct_url") or DEFAULT_DIRECT_URL))

    active_url_ref: dict[str, str] = {"url": ""}
    busy_ref: dict[str, bool] = {"busy": False}

    # ---- Header ----
    header = tk.Frame(root, bg=BG, padx=20, pady=14)
    header.pack(fill="x")
    title_col = tk.Frame(header, bg=BG)
    title_col.pack(side="left", fill="x", expand=True)
    tk.Label(
        title_col,
        text="智晤圆桌 · 桌面客户端",
        bg=BG,
        fg=TEXT,
        font=("Microsoft YaHei UI", 16, "bold"),
    ).pack(anchor="w")
    tk.Label(
        title_col,
        text="精简前端客户端 — 所有模型、画像与数据均在远端服务器运行（自动绕开 DualRoute）",
        bg=BG,
        fg=SUBTEXT,
        font=("Microsoft YaHei UI", 9),
    ).pack(anchor="w", pady=(2, 0))

    status_badge = tk.Label(
        header,
        text="未连接",
        bg=MUTED_BG,
        fg=MUTED_FG,
        font=("Microsoft YaHei UI", 9, "bold"),
        padx=12,
        pady=5,
    )
    status_badge.pack(side="right", anchor="center")

    def set_badge(text: str, kind: str = "muted") -> None:
        colors = {
            "ok": (GREEN_BG, GREEN_FG),
            "warn": (AMBER_BG, AMBER_FG),
            "err": (RED_BG, RED_FG),
            "muted": (MUTED_BG, MUTED_FG),
        }
        bg_c, fg_c = colors.get(kind, (MUTED_BG, MUTED_FG))
        status_badge.configure(text=text, bg=bg_c, fg=fg_c)

    # ---- Card 1: Mode & Connection Form ----
    form_card = tk.Frame(root, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=16, pady=14)
    form_card.pack(fill="x", padx=20, pady=(0, 12))

    mode_row = tk.Frame(form_card, bg=CARD)
    mode_row.pack(fill="x", pady=(0, 10))
    ttk.Label(mode_row, text="连接模式：", style="Section.TLabel").pack(side="left", padx=(0, 8))
    ttk.Radiobutton(
        mode_row,
        text="实验室服务器模式（SSH 加密隧道，默认）",
        variable=mode_var,
        value="lab",
        command=lambda: _refresh_mode_view(),
    ).pack(side="left", padx=(0, 12))
    ttk.Radiobutton(
        mode_row,
        text="直连 / 本机模式",
        variable=mode_var,
        value="direct",
        command=lambda: _refresh_mode_view(),
    ).pack(side="left")

    lab_frame = tk.Frame(form_card, bg=CARD)
    direct_frame = tk.Frame(form_card, bg=CARD)

    # Lab mode grid
    lab_frame.columnconfigure(1, weight=3)
    lab_frame.columnconfigure(3, weight=1)

    ttk.Label(lab_frame, text="服务器地址").grid(row=0, column=0, sticky="w", pady=4, padx=(0, 8))
    ttk.Entry(lab_frame, textvariable=host_var).grid(row=0, column=1, sticky="ew", pady=4, padx=(0, 12))
    ttk.Label(lab_frame, text="SSH 端口").grid(row=0, column=2, sticky="w", pady=4, padx=(0, 8))
    ttk.Entry(lab_frame, textvariable=ssh_port_var, width=10).grid(row=0, column=3, sticky="ew", pady=4)

    ttk.Label(lab_frame, text="SSH 用户名").grid(row=1, column=0, sticky="w", pady=4, padx=(0, 8))
    ttk.Entry(lab_frame, textvariable=user_var).grid(row=1, column=1, sticky="ew", pady=4, padx=(0, 12))
    ttk.Label(lab_frame, text="远端 / 本地端口").grid(row=1, column=2, sticky="w", pady=4, padx=(0, 8))
    ports_sub = tk.Frame(lab_frame, bg=CARD)
    ports_sub.grid(row=1, column=3, sticky="ew", pady=4)
    ttk.Entry(ports_sub, textvariable=remote_port_var, width=6).pack(side="left", expand=True, fill="x")
    tk.Label(ports_sub, text="→", bg=CARD, fg=SUBTEXT).pack(side="left", padx=2)
    ttk.Entry(ports_sub, textvariable=local_port_var, width=6).pack(side="left", expand=True, fill="x")

    ttk.Label(lab_frame, text="SSH 密码").grid(row=2, column=0, sticky="w", pady=4, padx=(0, 8))
    pw_entry = ttk.Entry(lab_frame, textvariable=password_var, show="*")
    pw_entry.grid(row=2, column=1, columnspan=3, sticky="ew", pady=4)

    ttk.Checkbutton(
        lab_frame,
        text="本机加密记住密码（Windows DPAPI，仅当前 Windows 账户可解密，绝不明文保存）",
        variable=remember_var,
    ).grid(row=3, column=0, columnspan=4, sticky="w", pady=(6, 2))

    # Direct mode form
    direct_frame.columnconfigure(1, weight=1)
    ttk.Label(direct_frame, text="服务访问地址").grid(row=0, column=0, sticky="w", pady=6, padx=(0, 8))
    ttk.Entry(direct_frame, textvariable=direct_url_var).grid(row=0, column=1, sticky="ew", pady=6)
    ttk.Label(
        direct_frame,
        text="示例：http://127.0.0.1:8000（本机沙盒）或校园网直连地址 http://172.16.x.x:18000",
        style="Muted.TLabel",
    ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(2, 4))

    def _refresh_mode_view() -> None:
        if mode_var.get() == "lab":
            direct_frame.pack_forget()
            lab_frame.pack(fill="x")
        else:
            lab_frame.pack_forget()
            direct_frame.pack(fill="x")

    _refresh_mode_view()

    # ---- Action Buttons ----
    btn_row = tk.Frame(form_card, bg=CARD)
    btn_row.pack(fill="x", pady=(12, 0))

    connect_open_btn = ttk.Button(
        btn_row,
        text="一键连接并打开窗口",
        style="Primary.TButton",
        command=lambda: _start_connect(auto_open=True),
    )
    connect_open_btn.pack(side="left", padx=(0, 8))

    probe_only_btn = ttk.Button(
        btn_row,
        text="仅建立隧道 / 检测",
        style="Secondary.TButton",
        command=lambda: _start_connect(auto_open=False),
    )
    probe_only_btn.pack(side="left", padx=(0, 8))

    open_win_btn = ttk.Button(
        btn_row,
        text="打开应用窗口",
        style="Secondary.TButton",
        state="disabled",
        command=lambda: _reopen_window(),
    )
    open_win_btn.pack(side="left", padx=(0, 8))

    disconnect_btn = ttk.Button(
        btn_row,
        text="断开连接",
        style="Danger.TButton",
        state="disabled",
        command=lambda: _disconnect(),
    )
    disconnect_btn.pack(side="right")

    # ---- Card 2: Live Remote Telemetry Card ----
    tele_card = tk.Frame(root, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=16, pady=12)
    tele_card.pack(fill="x", padx=20, pady=(0, 12))
    ttk.Label(tele_card, text="远端服务实时状态", style="Section.TLabel").pack(anchor="w", pady=(0, 8))

    tele_grid = tk.Frame(tele_card, bg=CARD)
    tele_grid.pack(fill="x")
    tele_grid.columnconfigure(1, weight=1)

    tele_vars = {
        "endpoint": tk.StringVar(value="未建立连接"),
        "model": tk.StringVar(value="—"),
        "orch": tk.StringVar(value="—"),
        "security": tk.StringVar(value="零 DeepSeek 外呼 · 本地加密配置"),
    }
    rows_meta = [
        ("本地访问 / 网卡", tele_vars["endpoint"]),
        ("推理模型与延迟", tele_vars["model"]),
        ("编排器与存储", tele_vars["orch"]),
        ("安全与隐私", tele_vars["security"]),
    ]
    for idx, (label, var) in enumerate(rows_meta):
        ttk.Label(tele_grid, text=label, style="Muted.TLabel").grid(row=idx, column=0, sticky="w", pady=3, padx=(0, 12))
        ttk.Label(tele_grid, textvariable=var).grid(row=idx, column=1, sticky="w", pady=3)

    # ---- Card 3: Activity Log ----
    log_card = tk.Frame(root, bg=CARD, highlightbackground=BORDER, highlightthickness=1, padx=16, pady=10)
    log_card.pack(fill="both", expand=True, padx=20, pady=(0, 16))
    ttk.Label(log_card, text="连接日志", style="Section.TLabel").pack(anchor="w", pady=(0, 6))

    log_box = tk.Text(
        log_card,
        height=7,
        bg="#F8FAFC",
        fg="#334155",
        font=("Consolas", 9),
        relief="flat",
        state="disabled",
        wrap="word",
    )
    log_box.pack(fill="both", expand=True)

    def append_log(msg: str) -> None:
        stamp = time.strftime("%H:%M:%S")
        line = f"[{stamp}] {msg}\n"

        def _write() -> None:
            log_box.configure(state="normal")
            log_box.insert("end", line)
            log_box.see("end")
            log_box.configure(state="disabled")

        root.after(0, _write)

    def set_busy(is_busy: bool) -> None:
        busy_ref["busy"] = is_busy

        def _apply() -> None:
            st = "disabled" if is_busy else "normal"
            connect_open_btn.configure(state=st)
            probe_only_btn.configure(state=st)
            open_win_btn.configure(state="normal" if (not is_busy and active_url_ref["url"]) else "disabled")
            disconnect_btn.configure(state="normal" if (not is_busy and (tunnel.is_running or active_url_ref["url"])) else "disabled")

        root.after(0, _apply)

    def _persist_current_form() -> None:
        try:
            save_client_config(
                {
                    "mode": mode_var.get(),
                    "ssh_host": host_var.get().strip(),
                    "ssh_port": int(ssh_port_var.get().strip() or DEFAULT_SSH_PORT),
                    "ssh_user": user_var.get().strip(),
                    "remote_port": int(remote_port_var.get().strip() or DEFAULT_REMOTE_PORT),
                    "local_port": int(local_port_var.get().strip() or DEFAULT_LOCAL_PORT),
                    "direct_url": direct_url_var.get().strip(),
                    "remember_password": remember_var.get(),
                    "password": password_var.get(),
                }
            )
        except Exception as exc:
            append_log(f"保存本机配置提示：{exc}")

    def _apply_probe_ui(probe: dict[str, Any], bind_ip: str | None) -> None:
        nic_tag = f"（绑定网卡 {bind_ip}，已绕开 DualRoute）" if bind_ip else "（直连模式）"
        tele_vars["endpoint"].set(f"{probe['root_url']}/ {nic_tag}")
        m_status = "在线就绪" if probe["model_healthy"] else "模型待就绪"
        tele_vars["model"].set(
            f"{probe['model_id']} · {m_status} · 推理探测 {probe['model_latency_ms']:.1f}ms / 隧道 RTT {probe['probe_rtt_ms']:.0f}ms"
        )
        orch_tag = f"{probe['orchestrator_topology']} (已启用)" if probe["orchestrator_enabled"] else "legacy (旁路)"
        workers_n = int(probe.get("session_workers") or 0)
        workers_tag = f" · 并发会话池: {workers_n} 路" if workers_n > 0 else ""
        tele_vars["orch"].set(f"编排器: {orch_tag} · 存储: {probe['storage_backend']}{workers_tag}")
        ds_tag = "零 DeepSeek 外呼（100% 本地量化模型）" if probe["deepseek_disabled"] else "注意：检测到外部 API 开关"
        spa_tag = "单源 SPA 就绪" if probe["single_origin_spa"] else "仅 API 模式"
        tele_vars["security"].set(f"{ds_tag} · {spa_tag}")
        set_badge("已连接 · 在线" if probe["model_healthy"] else "隧道已连 · 模型加载中", "ok" if probe["model_healthy"] else "warn")

    def _start_connect(*, auto_open: bool) -> None:
        if busy_ref["busy"]:
            return
        mode = mode_var.get()
        if mode == "lab" and not password_var.get():
            messagebox.showwarning(APP_TITLE, "请先输入实验室服务器 SSH 密码。")
            pw_entry.focus_set()
            return

        _persist_current_form()
        set_busy(True)
        set_badge("连接中…", "warn")

        def _worker() -> None:
            try:
                bind_ip: str | None = None
                if mode == "lab":
                    ssh_host = host_var.get().strip()
                    ssh_port = int(ssh_port_var.get().strip())
                    ssh_user = user_var.get().strip()
                    rport = int(remote_port_var.get().strip())
                    lport = int(local_port_var.get().strip())
                    pw = password_var.get()

                    if tunnel.is_running and tunnel.info is not None and (
                        tunnel.info.ssh_host == ssh_host
                        and tunnel.info.ssh_port == ssh_port
                        and tunnel.info.ssh_user == ssh_user
                        and tunnel.info.remote_port == rport
                    ):
                        t_info = tunnel.info
                        append_log(f"复用已建立的 SSH 隧道 {t_info.local_url} -> 远端 :{t_info.remote_port}")
                    else:
                        append_log(f"正在检测校园网出口并连接 {ssh_user}@{ssh_host}:{ssh_port} …")
                        t_info = tunnel.start(
                            ssh_host=ssh_host,
                            ssh_port=ssh_port,
                            ssh_user=ssh_user,
                            password=pw,
                            remote_port=rport,
                            preferred_local_port=lport,
                        )
                        append_log(
                            f"SSH 隧道已就绪：{t_info.local_url} -> 远端 127.0.0.1:{t_info.remote_port}"
                            + (f"（网卡 {t_info.bind_ip}）" if t_info.bind_ip else "")
                        )
                    target_url = t_info.local_url
                    bind_ip = t_info.bind_ip
                else:
                    tunnel.stop()
                    target_url = direct_url_var.get().strip().rstrip("/")
                    if not target_url:
                        raise ValueError("请输入服务访问地址。")
                    append_log(f"正在检测直连服务：{target_url} …")

                probe = probe_zhiwu_server(target_url, timeout_s=10.0)
                active_url_ref["url"] = probe["root_url"]
                root.after(0, lambda: _apply_probe_ui(probe, bind_ip))
                append_log(
                    f"服务探测成功：模型={probe['model_id']}，编排器={probe['orchestrator_topology']}，RTT={probe['probe_rtt_ms']}ms"
                )
                if auto_open:
                    launch_note = open_app_window(probe["root_url"])
                    append_log(f"{launch_note}：{probe['root_url']}/")
            except Exception as exc:
                err_msg = str(exc)
                append_log(f"连接失败：{err_msg}")
                root.after(0, lambda: set_badge("连接失败", "err"))

                fallback_local_url: str | None = None
                if mode == "lab":
                    probe_candidates: list[str] = []
                    cfg_direct = direct_url_var.get().strip().rstrip("/")
                    for cand in (cfg_direct, "http://127.0.0.1:18000", "http://127.0.0.1:8000"):
                        if cand and cand not in probe_candidates:
                            probe_candidates.append(cand)
                    for cand in probe_candidates:
                        try:
                            probe_zhiwu_server(cand, timeout_s=1.5)
                            fallback_local_url = cand
                            break
                        except Exception:
                            continue

                if fallback_local_url:
                    url_hit = fallback_local_url
                    append_log(f"检测到本机服务 {url_hit} 已就绪，可一键切换至「直连 / 本机模式」。")

                    def _offer_local_switch() -> None:
                        choice = messagebox.askyesno(
                            APP_TITLE,
                            f"{err_msg}\n\n检测到本机测试服务 {url_hit} 正在运行，是否立即切换为「直连 / 本机模式」并打开最新界面？",
                        )
                        if choice:
                            mode_var.set("direct")
                            direct_url_var.set(url_hit)
                            _refresh_mode_view()
                            _start_connect(auto_open=auto_open)

                    root.after(0, _offer_local_switch)
                else:
                    root.after(0, lambda: messagebox.showerror(APP_TITLE, f"连接未能完成：\n{err_msg}"))
            finally:
                set_busy(False)

        threading.Thread(target=_worker, name="zhiwu-connect", daemon=True).start()

    def _reopen_window() -> None:
        url = active_url_ref["url"]
        if not url:
            return
        note = open_app_window(url)
        append_log(f"{note}：{url}/")

    def _disconnect() -> None:
        tunnel.stop()
        active_url_ref["url"] = ""
        tele_vars["endpoint"].set("未建立连接")
        tele_vars["model"].set("—")
        tele_vars["orch"].set("—")
        set_badge("已断开", "muted")
        open_win_btn.configure(state="disabled")
        disconnect_btn.configure(state="disabled")
        append_log("已安全断开 SSH 隧道并释放本地监听端口。")

    def _on_close() -> None:
        _persist_current_form()
        tunnel.stop()
        root.destroy()

    root.protocol("WM_DELETE_WINDOW", _on_close)
    append_log("客户端已就绪。关闭本窗口时会自动安全断开 SSH 隧道。")
    if cfg.get("remember_password") and cfg.get("password"):
        append_log("已通过 Windows DPAPI 安全载入当前用户加密保存的 SSH 凭据。")
    root.mainloop()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=f"{APP_TITLE} v{APP_VERSION}")
    parser.add_argument("--self-test", action="store_true", help="Run headless E2E tunnel & server probe self-test")
    parser.add_argument("--cred-file", default="", help="External JSON credentials file (for --self-test only)")
    parser.add_argument("--result-file", default="", help="Optional path to write JSON self-test result")
    args = parser.parse_args()

    if args.self_test:
        if not args.cred_file:
            _attach_parent_console_if_needed()
            print("ERROR: --self-test requires --cred-file <path>", file=sys.stderr)
            return 2
        return run_self_test(args.cred_file, args.result_file)

    return launch_gui()


if __name__ == "__main__":
    raise SystemExit(main())
