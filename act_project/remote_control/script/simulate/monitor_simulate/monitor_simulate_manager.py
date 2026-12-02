"""MonitorSimulateManager：保存仿真运动过程及对应的第一人称图像。"""

import base64
import copy
import json
from pathlib import Path
import re
import threading
import time
from typing import TYPE_CHECKING, Any, Optional

from function.LogicSystem import BaseService, LogicSystem
from function.TaskHandle import TaskHandle
from function.TaskSystem import TaskSystem

if TYPE_CHECKING:
    from simulate.arm_simulate.arm_actor import ArmActor
    from simulate.arm_simulate.arm_manager import ArmSimulateManager
    from simulate.cube_simulate.cube_actor import CubeActor

RECORD_PREFIX = "_IK_motion_"
_RECORD_NAME = re.compile(rf"^{RECORD_PREFIX}(\d+)$")


class MonitorSimulateManager(BaseService):
    """线程安全的磁盘记录器；每条记录可直接交给 ArmManager 回放。"""

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}
        self._lock: threading.Lock = threading.Lock()
        self._storage_dir: Path = Path(__file__).resolve().parent / "records"
        self._next_index: int = 1

    def init(self, *args: Any, **kwargs: Any) -> None:
        """创建存储目录，并把上次运行保存的记录重新加载到内存。"""
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        with self._lock:
            self._records.clear()
            self._next_index = 1
            for record_dir in self._storage_dir.iterdir():
                match = _RECORD_NAME.match(record_dir.name)
                if match:
                    self._next_index = max(self._next_index, int(match.group(1)) + 1)
                record_path = record_dir / "record.json"
                if not record_path.is_file():
                    continue
                try:
                    record = json.loads(record_path.read_text(encoding="utf-8"))
                except Exception as e:
                    print(f"[MonitorSimulate] 跳过损坏的 {record_dir.name}: {e}")
                    continue
                for frame in record["frames"]:
                    image_path = record_dir / frame["wrist_jpeg"]
                    try:
                        frame["wrist_jpeg"] = image_path.read_bytes()
                    except FileNotFoundError:
                        frame["wrist_jpeg"] = b""  # 丢帧图也不让 init 整个挂掉
                self._records[record["id"]] = record

    def unload(self) -> None:
        # 先停止采样与回放任务，再清空内存索引；磁盘记录保留，下次 init 自动恢复。
        TASK_SYSTEM = TaskSystem.getInstance()
        try:
            REPLAY_TASK = TASK_SYSTEM.get_task_by_name("monitor-replay")
        except KeyError:
            pass
        else:
            TASK_ID = REPLAY_TASK.task_id
            if TASK_ID is not None:
                TASK_SYSTEM.cancel(TASK_ID)
                REPLAY_TASK.join(timeout_s=2.0)
        RECORD_IDS = [
            TASK.name.removeprefix("monitor-record-")
            for TASK in TASK_SYSTEM.get_tasks()
            if not TASK.done and TASK.name.startswith("monitor-record-")
        ]
        for RECORD_ID in RECORD_IDS:
            self.stop_recording(RECORD_ID, "stopped", {"reason": "monitor unload"})
        with self._lock:
            self._records.clear()

    # ---------- Set ----------
    # 无简单 setter；录制相关操作归入「其他」。

    # ---------- Get ----------
    def get_record(self, record_id: str) -> dict[str, Any]:
        """返回含 JPEG 字节的快照，可直接用于 replay。"""
        with self._lock:
            return copy.deepcopy(self._records[record_id])

    def list_records(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "id": record_id,
                    "created_at": record["created_at"],
                    "status": record["status"],
                    "frame_count": len(record["frames"]),
                    "result": record.get("result", {}),
                }
                for record_id, record in self._records.items()
            ]

    def export_record(self, record_id: str) -> dict[str, Any]:
        """返回可直接 JSON 序列化的导出快照（图像已 base64）。"""
        record = self.get_record(record_id)
        if record is None:
            raise KeyError(record_id)
        payload = copy.deepcopy(record)
        for frame in payload["frames"]:
            jpg = frame.get("wrist_jpeg", b"")
            if isinstance(jpg, bytes):
                frame["wrist_jpeg"] = base64.b64encode(jpg).decode("ascii")
        return payload

    # ---------- 其他 ----------
    def replay_record(self, record_id: str) -> dict[str, Any]:
        """按记录帧回放机械臂与方块状态。"""
        from simulate.arm_simulate.arm_manager import ArmSimulateManager

        try:
            REPLAY_TASK = TaskSystem.getInstance().get_task_by_name("monitor-replay")
        except KeyError:
            pass
        else:
            if not REPLAY_TASK.done:
                return {"ok": False, "reason": "已有记录正在回放"}
        try:
            RECORD = self.get_record(record_id)
        except KeyError:
            return {"ok": False, "reason": f"记录 {record_id} 不存在"}
        FRAMES = RECORD.get("frames") or []
        if not FRAMES:
            return {"ok": False, "reason": "记录没有帧数据"}

        ARM_MANAGER = LogicSystem.getInstance().get(ArmSimulateManager)
        if not ARM_MANAGER.begin_motion():
            return {"ok": False, "reason": "已有运动在执行"}

        STOP_EVENT = threading.Event()

        def run() -> None:
            self._replay_frames(STOP_EVENT, FRAMES, ARM_MANAGER)

        HANDLE = TaskHandle("monitor-replay", run, STOP_EVENT)
        TaskSystem.getInstance().submit(HANDLE)
        STEPS = len(FRAMES)
        return {"ok": True, "steps": STEPS, "duration_s": round((STEPS - 1) / 30.0, 2)}

    def _replay_frames(
        self,
        stop_event: threading.Event,
        frames: list[dict[str, Any]],
        arm_manager: "ArmSimulateManager",
    ) -> None:
        from simulate.cube_simulate.cube_simulate_manager import CubeSimulateManager

        CUBE_MANAGER = LogicSystem.getInstance().get(CubeSimulateManager)
        try:
            for FRAME in frames:
                if stop_event.is_set():
                    return
                ANGLES = FRAME.get("angles_deg") or []
                if len(ANGLES) == 6:
                    arm_manager.set_motion_angles(*ANGLES)
                arm_manager.set_gripper(float(FRAME.get("gripper_mm", 0.0)))
                CUBE_POS = FRAME.get("cube_pos")
                if CUBE_POS:
                    CUBE_ROT = FRAME.get("cube_rot")
                    CUBE_MANAGER.set_cube_pose(
                        list(CUBE_POS),
                        list(CUBE_ROT) if CUBE_ROT else None,
                    )
                if stop_event.wait(1.0 / 30.0):
                    return
        finally:
            arm_manager.end_motion()

    def _write_record(self, record: dict) -> None:
        """调用方需持有锁；JSON 只存图像相对路径，JPEG 单独保存。"""
        record_dir = self._storage_dir / record["id"]
        (record_dir / "frames").mkdir(parents=True, exist_ok=True)
        payload = copy.deepcopy({k: v for k, v in record.items() if k != "frames"})
        payload["frames"] = []
        for index, frame in enumerate(record["frames"]):#每次记录时候全量写入
            jpg_bytes = frame.get("wrist_jpeg")
            item = copy.deepcopy({k: v for k, v in frame.items() if k != "wrist_jpeg"})
            item["wrist_jpeg"] = f"frames/{index:06d}.jpg"
            payload["frames"].append(item)
            # 同时把 JPEG 字节落盘（import_record 合成的、start_record+record_frame
            # 逐帧追加的都需要这一步，后者只是刚好 record_frame 已经写过同样文件）
            jpg_path = record_dir / item["wrist_jpeg"]
            if isinstance(jpg_bytes, bytes) and jpg_bytes:
                jpg_path.write_bytes(jpg_bytes)
            elif not jpg_path.is_file():
                jpg_path.write_bytes(b"")  # 占位：没有图像就空文件

        record_path = record_dir / "record.json"
        temp_path = record_dir / "record.json.tmp"
        temp_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        temp_path.replace(record_path)

    def start_recording(
        self,
        metadata: dict[str, Any],
        arm_actor: "ArmActor",
        cube_actor: "CubeActor",
    ) -> str:
        """启动记录会话，并由 Monitor 独立采集机械臂、方块和腕部画面。"""
        RECORD_ID = self.start_record(metadata)

        STOP_EVENT = threading.Event()

        def run() -> None:
            self._record_loop(STOP_EVENT, RECORD_ID, arm_actor, cube_actor)

        HANDLE = TaskHandle(f"monitor-record-{RECORD_ID}", run, STOP_EVENT)
        TaskSystem.getInstance().submit(HANDLE)
        return RECORD_ID

    def stop_recording(
        self,
        record_id: Optional[str],
        status: str,
        result: Optional[dict[str, Any]] = None,
    ) -> None:
        """停止指定采样线程，等待最后一帧完成后写入记录结果。"""
        if record_id is None:
            return
        TASK_SYSTEM = TaskSystem.getInstance()
        try:
            RECORD_TASK = TASK_SYSTEM.get_task_by_name(f"monitor-record-{record_id}")
        except KeyError:
            pass
        else:
            TASK_ID = RECORD_TASK.task_id
            if TASK_ID is not None:
                TASK_SYSTEM.cancel(TASK_ID)
                RECORD_TASK.join(timeout_s=1.0)
        self.finish_record(record_id, status, result)

    def _record_loop(
        self,
        stop_event: threading.Event,
        record_id: str,
        arm_actor: "ArmActor",
        cube_actor: "CubeActor",
    ) -> None:
        """以 30 Hz 采集 Actor 基础状态，直到对应记录会话停止。"""
        while not stop_event.is_set():
            ARM_STATE = arm_actor.get_state()
            CUBE_POS, CUBE_ROT = cube_actor.get_cube_pose()
            FRAME = {
                "t": round(time.time(), 4),
                "angles_deg": ARM_STATE["angles_deg"],
                "gripper_mm": ARM_STATE["gripper_mm"],
                "cube_pos": CUBE_POS,
                "cube_rot": CUBE_ROT,
            }
            self.record_frame(record_id, FRAME, arm_actor.get_frame("wrist"))
            if stop_event.wait(1.0 / 30.0):
                return

    def start_record(self, metadata: dict[str, Any]) -> str:
        with self._lock:
            record_id = f"{RECORD_PREFIX}{self._next_index:02d}"
            self._next_index += 1
            record = {
                "id": record_id,
                "created_at": time.time(),
                "status": "recording",
                "metadata": copy.deepcopy(metadata),
                "frames": [],
                "result": {},
            }
            self._records[record_id] = record
            self._write_record(record)
        return record_id

    def record_frame(self, record_id: str, frame: dict, wrist_jpeg: bytes) -> None:
        item = copy.deepcopy(frame)
        item["wrist_jpeg"] = bytes(wrist_jpeg)
        with self._lock:
            record = self._records[record_id]
            image_path = (
                self._storage_dir / record_id / "frames"
                / f"{len(record['frames']):06d}.jpg"
            )
            image_path.write_bytes(item["wrist_jpeg"])
            record["frames"].append(item)
            self._write_record(record)

    def finish_record(self, record_id: str, status: str, result: Optional[dict[str, Any]] = None) -> None:
        with self._lock:
            record = self._records[record_id]
            record["status"] = status
            record["finished_at"] = time.time()
            record["result"] = copy.deepcopy(result or {})
            self._write_record(record)

    def import_record(self, record_dict: dict) -> str:
        """接收含 JPEG 字节的完整记录字典，分配新序号落盘。

        record_dict 的 frames[].wrist_jpeg 接受三种形式：
          - bytes：内部调用方
          - Base64 字符串：从网页上传
          - 缺失：当作无图像帧
        """
        with self._lock:
            record_id = f"{RECORD_PREFIX}{self._next_index:02d}"
            self._next_index += 1
            record = copy.deepcopy(record_dict)
            record["id"] = record_id
            record.setdefault("created_at", time.time())
            record.setdefault("status", "completed")
            record.setdefault("metadata", {})
            record.setdefault("frames", [])
            record.setdefault("result", {})
            for frame in record["frames"]:
                raw = frame.get("wrist_jpeg")
                if isinstance(raw, str):
                    frame["wrist_jpeg"] = base64.b64decode(raw)
                elif not isinstance(raw, bytes):
                    frame["wrist_jpeg"] = b""
            self._records[record_id] = record
            self._write_record(record)
        return record_id
