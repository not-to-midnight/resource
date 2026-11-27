"""ServerSimulateManager：仿真 HTTP 服务生命周期入口。"""

import threading
from http.server import ThreadingHTTPServer
from typing import Any

from function.LogicSystem import BaseService, LogicSystem


class ServerSimulateManager(BaseService):
    """负责启动和停止仿真 HTTP 服务。"""

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._httpd: ThreadingHTTPServer | None = None
        self._httpd_thread: threading.Thread | None = None
        self._port: int = 8080
        self._running: bool = False

    def init(self, *args: Any, **kwargs: Any) -> None:
        self.start()

    def unload(self) -> None:
        self.stop()

    def start(self) -> None:
        if self._running:
            return

        from simulate.arm_simulate.arm_manager import ArmSimulateManager
        from simulate.server_simulate.server import StreamHandler

        StreamHandler.actor = LogicSystem.getInstance().get(ArmSimulateManager).actor
        self._httpd = ThreadingHTTPServer(("0.0.0.0", self._port), StreamHandler)
        self._httpd_thread = threading.Thread(
            target=self._httpd.serve_forever,
            kwargs={"poll_interval": 0.5},
            name="simulate-http",
            daemon=True,
        )
        self._httpd_thread.start()
        self._running = True
        print(f"[ServerSimulate] 已启动 http://127.0.0.1:{self._port}")

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        if self._httpd_thread is not None:
            self._httpd_thread.join(timeout=2.0)
            self._httpd_thread = None
        print("[ServerSimulate] 已停止")

    # ---------- Set ----------
    def set_port(self, port: int) -> None:
        if self._running:
            raise RuntimeError("HTTP 服务运行时不能修改端口")
        self._port = port

    # ---------- Get ----------
    @property
    def port(self) -> int:
        return self._port

    @property
    def running(self) -> bool:
        return self._running
