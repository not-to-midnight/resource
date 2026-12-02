import threading
from typing import Callable, Optional


class TaskHandle:
  # ---------- 生命周期 ----------
    def __init__(
        self,
        name: str,
        body: Callable[[], None],
        cancel_event: threading.Event,
    ) -> None:
        self.task_id: Optional[int] = None
        self.name: str = name
        self._body: Callable[[], None] = body
        self._cancel_event: threading.Event = cancel_event
        self._done_event: threading.Event = threading.Event()
        self._start_lock: threading.Lock = threading.Lock()
        self._ok: Optional[bool] = None
        self._error: Optional[str] = None
        self._started: bool = False
        self._thread: threading.Thread = threading.Thread(target=self._run, name=name, daemon=True)

    def start(self) -> bool:
        """启动执行线程（一个句柄只启动一次）。返回 False=已启动过。"""
        with self._start_lock:
            if self._started:
                return False
            self._started = True
        self._thread.start()
        return True

    def join(self, timeout_s: Optional[float] = None) -> bool:
        """等待线程退出。返回 True=已退出，False=超时或在自身线程内调用。"""
        if self._thread is threading.current_thread():
            return False
        self._thread.join(timeout=timeout_s)
        return not self._thread.is_alive()

    # ---------- Set ----------
    def set_task_id(self, task_id: int) -> None:
        self.task_id = task_id

    # ---------- Get ----------
    @property
    def started(self) -> bool:
        """线程是否已启动。"""
        return self._started

    @property
    def done(self) -> bool:
        """任务是否已结束（自然完成 / 取消退出 / 外部定论，一视同仁）。"""
        return self._ok is not None

    @property
    def ok(self) -> Optional[bool]:
        """任务结果：None=运行中，True/False=已定论。"""
        return self._ok

    @property
    def error(self) -> Optional[str]:
        """失败原因；成功或运行中为 None。"""
        return self._error

    @property
    def cancel_requested(self) -> bool:
        """外部是否已请求取消（任务体在检查点读取它）。"""
        return self._cancel_event.is_set()

    # ---------- 其他 ----------
    def request_cancel(self) -> None:
        """外部请求取消（协作式：任务体在检查点自行退出后 _finish）。"""
        self._cancel_event.set()

    def _run(self) -> None:
        """线程体：执行业务函数，并把异常收敛成句柄结果。"""
        if self._cancel_event.is_set():
            self._finish(False, 'cancelled')
            return
        try:
            self._body()
        except Exception as exc:
            self._finish(False, repr(exc))
            return
        if not self.done:  # 任务体已自行定论（如取消）则不覆盖
            self._finish(True)

    def _finish(self, ok: bool, error: Optional[str] = None) -> None:
        """定论。这是 done 的唯一合法写入口——写完立即唤醒等待者。"""
        self._ok = ok
        self._error = error
        self._done_event.set()

    def wait_done(self, timeout_s: Optional[float] = None) -> bool:
        """阻塞到任务结束。返回 True=已结束，False=超时。"""
        return self._done_event.wait(timeout_s)

    def wait_cancel_requested(self, timeout_s: Optional[float] = None) -> bool:
        """阻塞到有人请求取消（给长任务的'可中止睡眠'用）。"""
        return self._cancel_event.wait(timeout_s)
