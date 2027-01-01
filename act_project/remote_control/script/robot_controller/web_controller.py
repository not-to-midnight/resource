"""浏览器机器人控制台：HTTP 前端转发到 robot_server.py 的 TCP 协议。"""

import argparse
import errno
import http.client
import json
import os
import pty
import secrets
import select
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

DEFAULT_ROBOT_IP = "192.168.0.41"
DEFAULT_ROBOT_PORT = 8888
DEFAULT_CAMERA_PORT = 8889
DEFAULT_HTTP_PORT = 8090
JOINT_COUNT = 6


class RobotClient:
    """保持一条机器人 TCP 连接，并确保请求/响应严格串行。"""

    def __init__(self, host: str, port: int) -> None:
        self.host = host
        self.port = port
        self._socket: socket.socket | None = None
        self._buffer = b""
        self._lock = threading.Lock()

    def _connect(self, timeout: float) -> None:
        if self._socket is None:
            self._socket = socket.create_connection((self.host, self.port), timeout=timeout)

    def _close(self) -> None:
        if self._socket is not None:
            try:
                self._socket.close()
            except OSError:
                pass
        self._socket = None
        self._buffer = b""

    def request(self, payload: Any, timeout: float = 5.0) -> dict:
        with self._lock:
            try:
                self._connect(timeout)
                assert self._socket is not None
                self._socket.settimeout(timeout)
                self._socket.sendall((json.dumps(payload) + "\n").encode("utf-8"))
                while b"\n" not in self._buffer:
                    chunk = self._socket.recv(4096)
                    if not chunk:
                        raise ConnectionError("机器人执行端已断开连接")
                    self._buffer += chunk
                line, self._buffer = self._buffer.split(b"\n", 1)
                return json.loads(line.decode("utf-8"))
            except (OSError, ValueError, ConnectionError):
                self._close()
                raise

    def stop_base(self) -> None:
        try:
            self.request({"cmd": "base_stop"}, timeout=2)
        except (OSError, ValueError, ConnectionError):
            pass


class TerminalSession:
    """单个基于 PTY 的 SSH 交互会话。"""

    def __init__(self, host: str, user: str, idle_timeout: float = 900.0) -> None:
        self.host = host
        self.user = user
        self.idle_timeout = idle_timeout
        self.token = secrets.token_urlsafe(24)
        self.master_fd, slave_fd = pty.openpty()
        self.process = subprocess.Popen(
            [
                "ssh", "-tt", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8",
                "-o", "ServerAliveInterval=15", "-o", "ServerAliveCountMax=2",
                f"{user}@{host}",
            ],
            stdin=slave_fd,
            stdout=slave_fd,
            stderr=slave_fd,
            close_fds=True,
            start_new_session=True,
        )
        os.close(slave_fd)
        os.set_blocking(self.master_fd, False)
        self.last_activity = time.monotonic()
        self._lock = threading.Lock()

    def write(self, text: str) -> None:
        if self.process.poll() is not None:
            raise ConnectionError("SSH 终端已经断开")
        data = text.encode("utf-8")
        with self._lock:
            os.write(self.master_fd, data)
            self.last_activity = time.monotonic()

    def read(self) -> str:
        chunks = []
        with self._lock:
            while True:
                ready, _, _ = select.select([self.master_fd], [], [], 0)
                if not ready:
                    break
                try:
                    chunk = os.read(self.master_fd, 16384)
                except OSError as exc:
                    if exc.errno == errno.EIO:
                        break
                    raise
                if not chunk:
                    break
                chunks.append(chunk)
        return b"".join(chunks).decode("utf-8", "replace")

    def close(self) -> None:
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=2)
        try:
            os.close(self.master_fd)
        except OSError:
            pass

    @property
    def closed(self) -> bool:
        return self.process.poll() is not None


class TerminalManager:
    """限制为一个 SSH 会话，并负责超时回收。"""

    def __init__(self, host: str, user: str) -> None:
        self.host = host
        self.user = user
        self._session: TerminalSession | None = None
        self._lock = threading.Lock()

    def open(self) -> TerminalSession:
        with self._lock:
            self._cleanup_locked()
            if self._session is not None:
                raise RuntimeError("已有机器人终端会话，请先关闭")
            self._session = TerminalSession(self.host, self.user)
            return self._session

    def get(self, token: str) -> TerminalSession:
        with self._lock:
            if self._session is None or not secrets.compare_digest(self._session.token, token):
                raise LookupError("终端会话不存在或已过期")
            idle = time.monotonic() - self._session.last_activity
            if idle > self._session.idle_timeout:
                self._session.close()
                self._session = None
                raise LookupError("终端会话已因闲置超时关闭")
            return self._session

    def close(self, token: str | None = None) -> None:
        with self._lock:
            if self._session is None:
                return
            if token is not None and not secrets.compare_digest(self._session.token, token):
                raise LookupError("终端会话不存在")
            self._session.close()
            self._session = None

    def _cleanup_locked(self) -> None:
        if self._session is None:
            return
        idle = time.monotonic() - self._session.last_activity
        if self._session.closed or idle > self._session.idle_timeout:
            self._session.close()
            self._session = None


class ControlHandler(BaseHTTPRequestHandler):
    robot: RobotClient
    terminal: TerminalManager
    camera_host: str
    camera_port: int
    allow_remote_terminal = False
    index_path = Path(__file__).with_name("web_controller.html")

    def do_GET(self) -> None:
        path = urlparse(self.path).path
        if path == "/api/state":
            self._forward({"cmd": "get_angles"}, timeout=5)
        elif path == "/api/terminal/read":
            self._terminal_read()
        elif path in ("/api/camera/wrist", "/api/camera/front"):
            self._camera_proxy(path.rsplit("/", 1)[-1])
        elif path in ("/", "/index.html"):
            self._serve_index()
        elif path == "/favicon.ico":
            self.send_response(204)
            self.end_headers()
        else:
            self._json_response({"ok": False, "error": "接口不存在"}, 404)

    def do_POST(self) -> None:
        path = urlparse(self.path).path
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if length > 65536:
                raise ValueError("请求内容过大")
            payload = json.loads(self.rfile.read(length) or b"{}")
        except (ValueError, json.JSONDecodeError) as exc:
            self._json_response({"ok": False, "error": f"请求 JSON 无效: {exc}"}, 400)
            return

        if path.startswith("/api/terminal/"):
            self._terminal_post(path, payload)
            return
        if path != "/api/command":
            self._json_response({"ok": False, "error": "接口不存在"}, 404)
            return

        command = payload.get("cmd") if isinstance(payload, dict) else None
        allowed = {
            "get_angles", "stop", "work_pose", "rest_pose",
            "gripper_open", "gripper_close", "gripper_angle",
            "base", "base_stop", "move", "grab_record", "grab_manual",
        }
        if command not in allowed:
            self._json_response({"ok": False, "error": f"不支持的命令: {command!r}"}, 400)
            return

        if command == "move":
            angles = payload.get("angles")
            if not isinstance(angles, list) or len(angles) != JOINT_COUNT:
                self._json_response({"ok": False, "error": "move 需要 6 个关节角"}, 400)
                return
            robot_payload: Any = [float(value) for value in angles]
        elif command == "base":
            robot_payload = {
                "cmd": "base",
                "vx": float(payload.get("vx", 0.0)),
                "wz": float(payload.get("wz", 0.0)),
            }
        elif command == "gripper_angle":
            robot_payload = {
                "cmd": "gripper_angle",
                "angle": float(payload.get("angle")),
            }
        elif command == "grab_record":
            robot_payload = {"cmd": command, "episodes": payload.get("episodes"), "record": payload.get("record", True)}
            if "strategies" in payload:
                robot_payload["strategies"] = payload["strategies"]
        elif command == "grab_manual":
            robot_payload = {"cmd": command, "strategy": payload.get("strategy"), "record": payload.get("record", False)}
        else:
            robot_payload = {"cmd": command}

        timeout = 70 if command == "rest_pose" else 35 if command == "work_pose" else 12 if command in ("grab_record", "grab_manual") else 5
        self._forward(robot_payload, timeout=timeout)

    def _terminal_allowed(self) -> bool:
        client_ip = self.client_address[0]
        return self.allow_remote_terminal or client_ip in ("127.0.0.1", "::1")

    def _terminal_post(self, path: str, payload: Any) -> None:
        if not self._terminal_allowed():
            self._json_response({"ok": False, "error": "机器人终端仅允许本机访问"}, 403)
            return
        try:
            if path == "/api/terminal/open":
                session = self.terminal.open()
                self._json_response({
                    "ok": True, "token": session.token,
                    "target": f"{self.terminal.user}@{self.terminal.host}",
                }, 200)
            elif path == "/api/terminal/write":
                token = str(payload.get("token", ""))
                text = payload.get("text", "")
                if not isinstance(text, str) or len(text) > 8192:
                    raise ValueError("终端输入必须是不超过 8192 字符的文本")
                self.terminal.get(token).write(text)
                self._json_response({"ok": True}, 200)
            elif path == "/api/terminal/close":
                self.terminal.close(str(payload.get("token", "")))
                self._json_response({"ok": True}, 200)
            else:
                self._json_response({"ok": False, "error": "接口不存在"}, 404)
        except (RuntimeError, LookupError, ValueError, OSError, ConnectionError) as exc:
            self._json_response({"ok": False, "error": str(exc)}, 409)

    def _terminal_read(self) -> None:
        if not self._terminal_allowed():
            self._json_response({"ok": False, "error": "机器人终端仅允许本机访问"}, 403)
            return
        token = parse_qs(urlparse(self.path).query).get("token", [""])[0]
        try:
            session = self.terminal.get(token)
            output = session.read()
            self._json_response({"ok": True, "output": output, "closed": session.closed}, 200)
        except (LookupError, OSError) as exc:
            self._json_response({"ok": False, "error": str(exc)}, 410)

    def _camera_proxy(self, camera: str) -> None:
        upstream = http.client.HTTPConnection(self.camera_host, self.camera_port, timeout=5)
        response_started = False
        try:
            upstream.request("GET", f"/{camera}", headers={"Cache-Control": "no-cache"})
            response = upstream.getresponse()
            if response.status != 200:
                raise ConnectionError(f"摄像头服务返回 HTTP {response.status}")
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
            response_started = True
            while True:
                chunk = response.read1(16384)
                if not chunk:
                    break
                self.wfile.write(chunk)
                self.wfile.flush()
        except (OSError, http.client.HTTPException, ConnectionError, BrokenPipeError) as exc:
            if not response_started:
                self.send_error(502, f"camera unavailable: {exc}")
        finally:
            upstream.close()

    def _forward(self, payload: Any, timeout: float) -> None:
        try:
            reply = self.robot.request(payload, timeout=timeout)
            self._json_response(reply, 200 if reply.get("ok") else 409)
        except (OSError, ValueError, ConnectionError) as exc:
            self._json_response({"ok": False, "error": f"无法连接机器人: {exc}"}, 503)

    def _serve_index(self) -> None:
        content = self.index_path.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def _json_response(self, data: dict, status: int) -> None:
        content = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(content)))
        self.end_headers()
        self.wfile.write(content)

    def log_message(self, format: str, *args: Any) -> None:
        return



class WebControllerApplication:
    """机器人网页控制服务的生命周期封装。"""

    # Lifecycle
    def __init__(
        self,
        robot_ip: str,
        robot_port: int,
        host: str,
        port: int,
        ssh_user: str,
        allow_remote_terminal: bool,
        camera_port: int = DEFAULT_CAMERA_PORT,
    ) -> None:
        self._robot_ip: str = robot_ip
        self._robot_port: int = robot_port
        self._camera_port: int = camera_port
        self._host: str = host
        self._port: int = port
        self._ssh_user: str = ssh_user
        self._allow_remote_terminal: bool = allow_remote_terminal
        self._server: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    def start(self, background: bool = True) -> None:
        if self._server is not None:
            raise RuntimeError("机器人网页控制服务已在运行")
        ControlHandler.robot = RobotClient(self._robot_ip, self._robot_port)
        ControlHandler.terminal = TerminalManager(self._robot_ip, self._ssh_user)
        ControlHandler.camera_host = self._robot_ip
        ControlHandler.camera_port = self._camera_port
        ControlHandler.allow_remote_terminal = self._allow_remote_terminal
        self._server = ThreadingHTTPServer((self._host, self._port), ControlHandler)
        print(f"网页控制台: http://127.0.0.1:{self._port}")
        print(f"机器人执行端: {self._robot_ip}:{self._robot_port}")
        TERMINAL_SCOPE = "局域网（高风险）" if self._allow_remote_terminal else "仅本机浏览器"
        print(f"机器人终端: ssh {self._ssh_user}@{self._robot_ip}，{TERMINAL_SCOPE}")
        if background:
            self._thread = threading.Thread(
                target=self._server.serve_forever,
                name="robot-web-controller",
                daemon=True,
            )
            self._thread.start()
        else:
            self._server.serve_forever()

    def stop(self) -> None:
        SERVER = self._server
        if SERVER is None:
            return
        ControlHandler.robot.stop_base()
        ControlHandler.terminal.close()
        SERVER.shutdown()
        SERVER.server_close()
        THREAD = self._thread
        if THREAD is not None and THREAD is not threading.current_thread():
            THREAD.join(timeout=3)
        self._thread = None
        self._server = None

    # Getters
    @property
    def running(self) -> bool:
        return self._server is not None and (
            self._thread is None or self._thread.is_alive()
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="机器人网页控制台")
    parser.add_argument("--robot-ip", default=DEFAULT_ROBOT_IP, help="robot_server.py 所在车机 IP")
    parser.add_argument("--robot-port", type=int, default=DEFAULT_ROBOT_PORT)
    parser.add_argument("--camera-port", type=int, default=DEFAULT_CAMERA_PORT, help="robot_server 摄像头端口")
    parser.add_argument("--host", default="0.0.0.0", help="网页监听地址")
    parser.add_argument("--port", type=int, default=DEFAULT_HTTP_PORT, help="网页端口")
    parser.add_argument("--ssh-user", default="robuster", help="车机 SSH 用户")
    parser.add_argument(
        "--allow-remote-terminal", action="store_true",
        help="允许非本机浏览器使用完整 SSH 终端（高风险）",
    )
    args = parser.parse_args()

    APPLICATION = WebControllerApplication(
        robot_ip=args.robot_ip,
        robot_port=args.robot_port,
        camera_port=args.camera_port,
        host=args.host,
        port=args.port,
        ssh_user=args.ssh_user,
        allow_remote_terminal=args.allow_remote_terminal,
    )
    try:
        APPLICATION.start(background=False)
    except KeyboardInterrupt:
        pass
    finally:
        APPLICATION.stop()


if __name__ == "__main__":
    main()
