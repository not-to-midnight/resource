"""ServerSimulateManager：仿真 HTTP 服务生命周期入口。"""

from http.server import ThreadingHTTPServer
import threading
from typing import Any

from function.LogicSystem import BaseService, LogicSystem
from function.TaskHandle import TaskHandle
from function.TaskSystem import TaskSystem


class ServerSimulateManager(BaseService):
    """负责启动和停止仿真 HTTP 服务。"""

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._httpd: ThreadingHTTPServer | None = None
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
        HTTPD = self._httpd

        STOP_EVENT = threading.Event()
        def run() -> None:
            if not STOP_EVENT.is_set():
                HTTPD.serve_forever(poll_interval=0.5)

        HANDLE = TaskHandle("simulate-http", run, STOP_EVENT)
        TaskSystem.getInstance().submit(HANDLE)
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
        TASK_SYSTEM = TaskSystem.getInstance()
        try:
            TASK = TASK_SYSTEM.get_task_by_name("simulate-http")
        except KeyError:
            pass
        else:
            TASK_ID = TASK.task_id
            if TASK_ID is not None:
                TASK_SYSTEM.cancel(TASK_ID)
                TASK.join(timeout_s=2.0)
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
