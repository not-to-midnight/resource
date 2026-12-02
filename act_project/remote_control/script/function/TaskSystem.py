from __future__ import annotations

import threading
from typing import Optional

from function.TaskHandle import TaskHandle


class TaskSystem:
    """后台任务调度系统：统一管理多个并发任务。"""

    _instance: Optional[TaskSystem] = None
    _instance_lock: threading.Lock = threading.Lock()

    # ---------- 生命周期 ----------
    def __new__(cls) -> TaskSystem:
        with cls._instance_lock:
            if cls._instance is None:
                INSTANCE = super().__new__(cls)
                INSTANCE._tasks = {}
                INSTANCE._lock = threading.Lock()
                INSTANCE._next_id = 0
                cls._instance = INSTANCE
        return cls._instance

    def __init__(self) -> None:
        self._tasks: dict[int, TaskHandle]
        self._lock: threading.Lock
        self._next_id: int

    @classmethod
    def getInstance(cls) -> TaskSystem:
        return cls()

    def init(self) -> None:
        self.clear_finished()

    def unload(self) -> None:
        HANDLES = self.get_running()
        self.cancel_all()
        for HANDLE in HANDLES:
            HANDLE.join()
        self.clear_finished()

    # ---------- Get ----------
    @property
    def running_count(self) -> int:
        """当前未结束的任务数量。"""
        with self._lock:
            return sum(1 for handle in self._tasks.values() if not handle.done)

    def get_task(self, task_id: int) -> TaskHandle:
        """按 id 取任务句柄；不存在抛 KeyError。"""
        with self._lock:
            if task_id not in self._tasks:
                raise KeyError(task_id)
            return self._tasks[task_id]

    def get_task_by_name(self, name: str) -> TaskHandle:
        """按名称取最后提交的任务句柄；不存在抛 KeyError。"""
        with self._lock:
            HANDLES = [handle for handle in self._tasks.values() if handle.name == name]
        if not HANDLES:
            raise KeyError(name)
        return HANDLES[-1]

    def is_running(self, name: str) -> bool:
        """是否有同名任务尚未结束；任务不存在视为未运行。"""
        try:
            return not self.get_task_by_name(name).done
        except KeyError:
            return False

    def get_tasks(self) -> list[TaskHandle]:
        """全部任务句柄快照（含已结束的）。"""
        with self._lock:
            return list(self._tasks.values())

    def get_running(self) -> list[TaskHandle]:
        """未结束的任务句柄快照。"""
        with self._lock:
            return [handle for handle in self._tasks.values() if not handle.done]

    # ---------- 其他 ----------
    def submit(self, handle: TaskHandle) -> TaskHandle:
        """登记并启动一个任务；多个任务并发执行，不受已有任务影响。"""
        with self._lock:
            TASK_ID = self._next_id
            self._next_id += 1
            handle.set_task_id(TASK_ID)
            self._tasks[TASK_ID] = handle
        handle.start()
        return handle

    def stop_task(self, name: str, timeout_s: Optional[float] = None) -> bool:
        """按名字取消并等待任务退出；任务不存在返回 False。"""
        try:
            HANDLE = self.get_task_by_name(name)
        except KeyError:
            return False
        with self._lock:
            self._tasks.pop(HANDLE.task_id, None)# 摘除登记，避免再次被查到
        HANDLE.request_cancel()
        HANDLE.join(timeout_s=timeout_s)
        return True

    def cancel_all(self) -> int:
        """取消全部未结束任务，返回被取消的任务数。"""
        with self._lock:
            HANDLES = [HANDLE for HANDLE in self._tasks.values() if not HANDLE.done]
            for HANDLE in HANDLES:
                self._tasks.pop(HANDLE.task_id, None)
        for HANDLE in HANDLES:
            HANDLE.request_cancel()
        return len(HANDLES)

    def join(self, task_id: int, timeout_s: Optional[float] = None) -> bool:
        """等待指定任务线程退出。返回 True=已退出，False=超时或不存在。"""
        with self._lock:
            HANDLE = self._tasks.get(task_id)
        if HANDLE is None:
            return False
        return HANDLE.join(timeout_s=timeout_s)

    def wait_all_done(self, timeout_s: Optional[float] = None) -> bool:
        """等待所有已提交任务结束。返回 True=全部结束，False=仍有未结束的。"""
        with self._lock:
            HANDLES = list(self._tasks.values())
        for handle in HANDLES:
            handle.wait_done(timeout_s=timeout_s)
        return all(handle.done for handle in HANDLES)

    def clear_finished(self) -> int:
        """清理已结束任务记录，返回清理数量。"""
        with self._lock:
            IDS = [tid for tid, handle in self._tasks.items() if handle.done]
            for tid in IDS:
                self._tasks.pop(tid, None)
        return len(IDS)
