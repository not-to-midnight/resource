"""MonitorSimulateManager：把仿真运动过程直接录成 LeRobotDataset v3。

磁盘上只保留一份数据（ACT 训练可直接读取），回放所需的关节角、夹爪开度、
方块位姿也都在同一个数据集里：前两者走 observation.state，方块位姿放在
privileged.* 下（ACT 不读取，仅回放/评估使用）。
"""

import atexit
import base64
import copy
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import threading
import time
from typing import TYPE_CHECKING, Any, Optional

import numpy as np

from function.LogicSystem import BaseService, LogicSystem
from function.TaskHandle import TaskHandle
from function.TaskSystem import TaskSystem
from simulate.config import HF_DATASETS_CACHE_DIR, LEROBOT_DIRNAME

if TYPE_CHECKING:
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    from simulate.arm_simulate.arm_actor import ArmActor
    from simulate.arm_simulate.arm_manager import ArmSimulateManager
    from simulate.cube_simulate.cube_actor import CubeActor

RECORD_PREFIX = "_IK_motion_"
_RECORD_NAME = re.compile(rf"^{RECORD_PREFIX}(\d+)$")
TASK_REPLAY = "monitor-replay"
TASK_RECORD_PREFIX = "monitor-record-"

# LeRobotDataset v3 相关常量
LEROBOT_REPO_ID = "local/simulate_ik_motion"
LEROBOT_ROBOT_TYPE = "mycobot_280_pi"
LEROBOT_FPS = 30
RECORDS_ROOT = Path("/data/lab416/robotdata")  # 录制数据放在数据盘，不占系统盘
LEROBOT_DEFAULT_TASK = "grasp the cube"
LEROBOT_STATE_KEY = "observation.state"
LEROBOT_ACTION_KEY = "action"
LEROBOT_IMAGE_KEY = "observation.images.wrist"
LEROBOT_STATE_NAMES = [
    "joint_1",
    "joint_2",
    "joint_3",
    "joint_4",
    "joint_5",
    "joint_6",
    "gripper",
]
# 仿真特权信息：不参与 ACT 输入（不以 observation./action 开头），只用于回放
LEROBOT_CUBE_POS_KEY = "privileged.cube_pos"
LEROBOT_CUBE_ROT_KEY = "privileged.cube_rot"
LEROBOT_RECORD_INDEX = "simulate_records.json"
CACHE_MARKER_NAME = "_dataset_cache_signature.json"
EPISODE_PREFIX = "episode_"  # 数据集没有记录索引时，用集数编号当记录 id


def _resolve_dataset_dir(name: str) -> Optional[Path]:
    """把下拉框里的目录名解析成数据盘下的 LeRobot 根目录；不存在或非法返回 None。

    兼容两种布局：<目录>/lerobot/meta/info.json（本程序录制）与 <目录>/meta/info.json。
    """
    if not name or name in (".", "..") or "/" in name or "\\" in name:
        return None
    ENTRY = RECORDS_ROOT / name
    if not ENTRY.is_dir():
        return None
    for CANDIDATE in (ENTRY / "lerobot", ENTRY):
        if (CANDIDATE / "meta" / "info.json").is_file():
            return CANDIDATE
    return None


class MonitorSimulateManager(BaseService):
    """线程安全的录制器；每条记录就是 LeRobotDataset 里的一个 episode。"""

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._records: dict[str, dict[str, Any]] = {}
        self._lock: threading.Lock = threading.Lock()
        self._storage_dir: Path = RECORDS_ROOT / LEROBOT_DIRNAME  # 每个实例写自己的数据集目录
        self._next_index: int = 1
        self._lerobot_lock: threading.Lock = threading.Lock()
        self._dataset: Optional["LeRobotDataset"] = None

    def init(self, *args: Any, **kwargs: Any) -> None:
        """创建存储目录，并从数据集 meta 里恢复记录索引。"""
        self._storage_dir.mkdir(parents=True, exist_ok=True)
        self._install_exit_hooks()
        with self._lock:
            self._records.clear()
            self._next_index = 1
            INDEX_PATH = self._index_path
            if not INDEX_PATH.is_file():
                return
            try:
                INDEX = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
            except Exception as e:
                print(f"[MonitorSimulate] 记录索引损坏，忽略: {e}")
                return
            for RECORD_ID, ENTRY in INDEX.items():
                RECORD = dict(ENTRY)
                RECORD["id"] = RECORD_ID
                RECORD["frames"] = []# 帧不常驻内存，按需从数据集读
                self._records[RECORD_ID] = RECORD
                MATCH = _RECORD_NAME.match(RECORD_ID)
                if MATCH:
                    self._next_index = max(self._next_index, int(MATCH.group(1)) + 1)

    def unload(self) -> None:
        # 记录已实时落成 episode，这里只需停掉采样与回放任务。
        TaskSystem.getInstance().stop_task(TASK_REPLAY, timeout_s=2.0)
        RECORD_IDS = [
            TASK.name.removeprefix(TASK_RECORD_PREFIX)
            for TASK in TaskSystem.getInstance().get_tasks()
            if not TASK.done and TASK.name.startswith(TASK_RECORD_PREFIX)
        ]
        for RECORD_ID in RECORD_IDS:
            self.stop_recording(RECORD_ID, "stopped", {"reason": "monitor unload"})
        self._close_lerobot_dataset()
        self._clear_parquet_cache()
        with self._lock:
            self._records.clear()

    # ---------- Get ----------
    @property
    def lerobot_root(self) -> Path:
        """LeRobotDataset 的本地根目录。"""
        return self._storage_dir / "lerobot"

    @property
    def _index_path(self) -> Path:
        """记录索引文件（只存元信息，帧数据在 parquet 里）。"""
        return self.lerobot_root / "meta" / LEROBOT_RECORD_INDEX

    @property
    def dataset_name(self) -> str:
        """当前实例写入的数据集目录名（数据盘下的一级目录）。"""
        return self._storage_dir.name

    def get_record(self, record_id: str, with_images: bool = True) -> dict[str, Any]:
        """返回回放/导出用的记录快照；帧按需从数据集还原。"""
        with self._lock:
            if record_id not in self._records:
                raise KeyError(record_id)
            RECORD = copy.deepcopy(self._records[record_id])
            EPISODE_INDEX = RECORD.get("episode_index")
        if RECORD.get("frames"):
            if not with_images:
                for FRAME in RECORD["frames"]:
                    FRAME.pop("wrist_jpeg", None)
            return RECORD
        RECORD["frames"] = self._load_frames(EPISODE_INDEX, with_images)
        return RECORD

    def list_records(self) -> list[dict]:
        with self._lock:
            return [
                {
                    "id": record_id,
                    "created_at": record.get("created_at"),
                    "status": record.get("status"),
                    "frame_count": record.get("frame_count", len(record.get("frames") or [])),
                    "result": copy.deepcopy(record.get("result", {})),
                }
                for record_id, record in self._records.items()
            ]

    def get_record_from(self, dataset: str, record_id: str, with_images: bool = True) -> dict[str, Any]:
        """返回其他数据集目录里的记录快照（只读），帧从该数据集还原，不写入当前数据集。"""
        ROOT = _resolve_dataset_dir(dataset)
        if ROOT is None:
            raise KeyError(f"数据集 {dataset} 不存在")
        ENTRY = self._read_dataset_index(ROOT).get(record_id)
        if ENTRY is None:
            # 没有记录索引的数据集：文件名叫 episode_000123 时直接按集数取
            if not record_id.startswith(EPISODE_PREFIX):
                raise KeyError(record_id)
            ENTRY = {"episode_index": int(record_id.removeprefix(EPISODE_PREFIX)), "status": "dataset"}
        EPISODE_INDEX = ENTRY.get("episode_index")
        if EPISODE_INDEX is None:
            raise ValueError(f"记录 {record_id} 没有对应的数据集 episode")
        RECORD = copy.deepcopy(ENTRY)
        RECORD["id"] = record_id
        RECORD["dataset"] = dataset
        RECORD["frames"] = self._load_frames(int(EPISODE_INDEX), with_images, root=ROOT)
        return RECORD

    def export_record(self, record_id: str, dataset: Optional[str] = None) -> dict[str, Any]:
        """返回可直接 JSON 序列化的导出快照（图像已 base64）；给 dataset 时导出该数据集的记录。"""
        RECORD = self.get_record_from(dataset, record_id, with_images=True) if dataset else self.get_record(
            record_id, with_images=True
        )
        for FRAME in RECORD["frames"]:
            IMAGE = FRAME.get("wrist_jpeg", b"")
            if isinstance(IMAGE, bytes):
                FRAME["wrist_jpeg"] = base64.b64encode(IMAGE).decode("ascii")
        return RECORD

    # ---------- 其他 ----------
    # ---- 回放 ----
    def replay_record(self, record_id: str, dataset: Optional[str] = None) -> dict[str, Any]:
        """按记录帧回放机械臂与方块状态；给 dataset 时直接回放该数据集的记录，无需先导入。"""
        from simulate.arm_simulate.arm_manager import ArmSimulateManager

        TASK_SYSTEM = TaskSystem.getInstance()
        if TASK_SYSTEM.is_running(TASK_REPLAY):
            return {"ok": False, "reason": "已有记录正在回放"}
        try:
            RECORD = (
                self.get_record_from(dataset, record_id, with_images=False)
                if dataset
                else self.get_record(record_id, with_images=False)
            )
        except (KeyError, ValueError) as e:
            return {"ok": False, "reason": str(e.args[0]) if e.args else f"记录 {record_id} 不存在"}
        FRAMES = RECORD.get("frames") or []
        if not FRAMES:
            return {"ok": False, "reason": "记录没有帧数据"}

        ARM_MANAGER = LogicSystem.getInstance().get(ArmSimulateManager)
        if not ARM_MANAGER.begin_motion():
            return {"ok": False, "reason": "已有运动在执行"}

        STOP_EVENT = threading.Event()

        def run() -> None:
            self._replay_frames(STOP_EVENT, FRAMES, ARM_MANAGER)

        HANDLE = TaskHandle(TASK_REPLAY, run, STOP_EVENT)
        TASK_SYSTEM.submit(HANDLE)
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
                arm_manager.set_motion_angles(*FRAME["angles_deg"])
                arm_manager.set_gripper(float(FRAME["gripper_mm"]))
                CUBE_MANAGER.set_cube_pose(
                    list(FRAME["cube_pos"]),
                    list(FRAME["cube_rot"]),
                )
                if stop_event.wait(1.0 / 30.0):
                    return
        finally:
            arm_manager.end_motion()

    # ---- 录制会话 ----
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

        HANDLE = TaskHandle(f"{TASK_RECORD_PREFIX}{RECORD_ID}", run, STOP_EVENT)
        TaskSystem.getInstance().submit(HANDLE)
        return RECORD_ID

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
                "angles_deg": ARM_STATE["angles_deg"],
                "gripper_mm": ARM_STATE["gripper_mm"],
                "cube_pos": CUBE_POS,
                "cube_rot": CUBE_ROT,
            }
            self.record_frame(record_id, FRAME, arm_actor.get_frame("wrist"))
            if stop_event.wait(1.0 / 30.0):
                return

    def stop_recording(
        self,
        record_id: Optional[str],
        status: str,
        result: Optional[dict[str, Any]] = None,
    ) -> None:
        """停止指定采样线程，等待最后一帧完成后落成 episode。"""
        if record_id is None:
            return
        TaskSystem.getInstance().stop_task(f"{TASK_RECORD_PREFIX}{record_id}", timeout_s=1.0)
        self.finish_record(record_id, status, result)

    def start_record(self, metadata: dict[str, Any]) -> str:
        with self._lock:
            RECORD_ID = f"{RECORD_PREFIX}{self._next_index:02d}"
            self._next_index += 1
            self._records[RECORD_ID] = {
                "id": RECORD_ID,
                "created_at": time.time(),
                "status": "recording",
                "metadata": copy.deepcopy(metadata),
                "frames": [],# 仅在录制期间驻留内存
                "frame_count": 0,
                "episode_index": None,
                "result": {},
            }
        self._persist_index()
        return RECORD_ID

    def record_frame(self, record_id: str, frame: dict[str, Any], wrist_jpeg: bytes) -> None:
        """只追加到内存；落盘统一在 finish_record 里完成，避免拖慢 30Hz 采样。"""
        FRAME_ITEM = copy.deepcopy(frame)
        FRAME_ITEM["wrist_jpeg"] = bytes(wrist_jpeg)
        with self._lock:
            self._records[record_id]["frames"].append(FRAME_ITEM)

    def finish_record(self, record_id: str, status: str, result: Optional[dict[str, Any]] = None) -> None:
        with self._lock:
            RECORD = self._records.get(record_id)
            if RECORD is None:
                return
            RECORD["status"] = status
            RECORD["finished_at"] = time.time()
            RECORD["result"] = copy.deepcopy(result or {})
            FRAMES = list(RECORD.get("frames") or [])
            SNAPSHOT = copy.deepcopy(RECORD)# 出锁后再转数据集，不阻塞录制线程

        EPISODE_INDEX: Optional[int] = None
        if FRAMES:
            try:
                EPISODE_INDEX = self._write_lerobot_episode(SNAPSHOT)
            except Exception as e:
                print(f"[MonitorSimulate] 记录 {record_id} 写入数据集失败: {e}")

        with self._lock:
            RECORD = self._records[record_id]
            RECORD["frame_count"] = len(FRAMES)
            RECORD["episode_index"] = EPISODE_INDEX
            if EPISODE_INDEX is not None:
                RECORD["frames"] = []# 已落盘，释放内存
            elif FRAMES:
                RECORD["status"] = "write_failed"  # 落盘失败：前端标灰，避免被当成可用数据
                RECORD["frames"] = []# 没落盘，帧留在内存没有意义
        self._persist_index()

    def import_record(self, record_dict: dict[str, Any]) -> str:
        """接收含图像字节的完整记录字典，转成数据集里的一个 episode。

        record_dict 的 frames[].wrist_jpeg 接受三种形式：
          - bytes：内部调用方
          - Base64 字符串：从网页上传
          - 缺失：当作无图像帧
        """
        RECORD_ID = self.start_record(record_dict.get("metadata", {}))
        for FRAME in record_dict.get("frames", []):
            RAW = FRAME.get("wrist_jpeg")
            if isinstance(RAW, str):
                IMAGE = base64.b64decode(RAW)
            elif isinstance(RAW, bytes):
                IMAGE = RAW
            else:
                IMAGE = b""
            self.record_frame(RECORD_ID, FRAME, IMAGE)
        self.finish_record(
            RECORD_ID,
            record_dict.get("status", "completed"),
            record_dict.get("result", {}),
        )
        return RECORD_ID

    # ---- 跨数据集导入 ----
    def list_datasets(self) -> list[dict[str, Any]]:
        """列出数据盘下所有 LeRobot 数据集，供记录导入下拉框选择。"""
        DATASETS: list[dict[str, Any]] = []
        for ENTRY in sorted(RECORDS_ROOT.iterdir()):
            if not ENTRY.is_dir():
                continue
            ROOT = _resolve_dataset_dir(ENTRY.name)
            if ROOT is None:
                continue
            try:
                INFO = json.loads((ROOT / "meta" / "info.json").read_text(encoding="utf-8"))
            except (OSError, ValueError):
                continue
            DATASETS.append({
                "name": ENTRY.name,
                "episodes": int(INFO.get("total_episodes", 0)),
                "records": len(self._read_dataset_index(ROOT)),
                "current": ROOT == self.lerobot_root,
            })
        return DATASETS

    def list_records_from(self, dataset: str) -> list[dict[str, Any]]:
        """列出指定数据集目录里的记录（只读，不切换当前录制目录）。"""
        ROOT = _resolve_dataset_dir(dataset)
        if ROOT is None:
            raise KeyError(dataset)
        INDEX = self._read_dataset_index(ROOT)
        if INDEX:
            return [
                {
                    "id": RECORD_ID,
                    "created_at": ENTRY.get("created_at"),
                    "status": ENTRY.get("status"),
                    "frame_count": ENTRY.get("frame_count", 0),
                    "episode_index": ENTRY.get("episode_index"),
                    "result": copy.deepcopy(ENTRY.get("result", {})),
                    "dataset": dataset,
                }
                for RECORD_ID, ENTRY in INDEX.items()
            ]
        # 没有记录索引：按数据集集数补齐，episode_index 直接当记录 id
        try:
            INFO = json.loads((ROOT / "meta" / "info.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return []
        return [
            {
                "id": f"{EPISODE_PREFIX}{INDEX:06d}",
                "created_at": None,
                "status": "dataset",
                "frame_count": 0,
                "episode_index": INDEX,
                "result": {},
                "dataset": dataset,
            }
            for INDEX in range(int(INFO.get("total_episodes", 0)))
        ]

    @staticmethod
    def _read_dataset_index(root: Path) -> dict[str, Any]:
        """读数据集 meta 下的记录索引；没有或损坏都当作空。"""
        PATH = root / "meta" / LEROBOT_RECORD_INDEX
        if not PATH.is_file():
            return {}
        try:
            DATA = json.loads(PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return DATA if isinstance(DATA, dict) else {}

    def _persist_index(self) -> None:
        """把记录索引写进数据集 meta，帧数据本身只存在 parquet 里。"""
        with self._lock:
            INDEX: dict[str, Any] = {}
            for RECORD_ID, RECORD in self._records.items():
                INDEX[RECORD_ID] = {
                    "created_at": RECORD.get("created_at"),
                    "finished_at": RECORD.get("finished_at"),
                    "status": RECORD.get("status"),
                    "metadata": RECORD.get("metadata", {}),
                    "result": RECORD.get("result", {}),
                    "frame_count": RECORD.get("frame_count", len(RECORD.get("frames") or [])),
                    "episode_index": RECORD.get("episode_index"),
                }
            INDEX_PATH = self._index_path
        if not self.lerobot_root.is_dir():
            return
        INDEX_PATH.parent.mkdir(parents=True, exist_ok=True)
        TEMP_PATH = INDEX_PATH.with_suffix(".json.tmp")
        TEMP_PATH.write_text(json.dumps(INDEX, ensure_ascii=False, indent=2), encoding="utf-8")
        TEMP_PATH.replace(INDEX_PATH)

    # ---- 数据集写入 ----
    def _write_lerobot_episode(self, record: dict[str, Any]) -> Optional[int]:
        """把一条完整记录转换成一个 LeRobotDataset episode，返回 episode_index。"""
        from simulate.arm_simulate.arm_actor import GRIPPER_MAX_M

        FRAMES = record["frames"]
        IMAGES = [self._load_image(FRAME["wrist_jpeg"]) for FRAME in FRAMES]
        WIDTH, HEIGHT = IMAGES[0].size
        GRIPPER_MAX_MM = GRIPPER_MAX_M * 1000.0

        with self._lerobot_lock:# 多条记录可能并发收尾，串行写同一个数据集
            DATASET = self._get_lerobot_dataset(HEIGHT, WIDTH)
            EPISODE_INDEX = DATASET.meta.total_episodes
            TASK = self._resolve_task(record)
            STATES = [self._state_vector(FRAME, GRIPPER_MAX_MM) for FRAME in FRAMES]
            for INDEX, FRAME in enumerate(FRAMES):
                ACTION = STATES[INDEX + 1] if INDEX + 1 < len(STATES) else STATES[INDEX]
                CUBE_POS, CUBE_ROT = self._cube_vectors(FRAME)
                DATASET.add_frame(
                    {
                        LEROBOT_STATE_KEY: STATES[INDEX],
                        LEROBOT_ACTION_KEY: ACTION,
                        LEROBOT_IMAGE_KEY: IMAGES[INDEX],
                        LEROBOT_CUBE_POS_KEY: CUBE_POS,
                        LEROBOT_CUBE_ROT_KEY: CUBE_ROT,
                        "task": TASK,
                    }
                )
            DATASET.save_episode()
            DATASET.finalize()# 关掉 parquet writer，数据集立即可被 LeRobotDataset 加载
            self._advance_incremental_files(DATASET)
        return EPISODE_INDEX

    @staticmethod
    def _advance_incremental_files(dataset: "LeRobotDataset") -> None:
        """复用实例继续追加时，把数据与 episode 元信息都切到下一个文件。

        库在 writer 被关闭后继续录制时会重开同一个文件，直接截断已写入的 episode，
        因此每集收尾后必须显式推进文件序号。
        """
        from lerobot.datasets.utils import update_chunk_file_indices

        dataset._writer_closed_for_reading = True
        META = dataset.meta
        LATEST = META.latest_episode
        if LATEST is None:
            return
        CHUNK_INDEX, FILE_INDEX = update_chunk_file_indices(
            LATEST["meta/episodes/chunk_index"][0],
            LATEST["meta/episodes/file_index"][0],
            META.chunks_size,
        )
        LATEST["meta/episodes/chunk_index"] = [CHUNK_INDEX]
        LATEST["meta/episodes/file_index"] = [FILE_INDEX]

    def _get_lerobot_dataset(self, height: int, width: int) -> "LeRobotDataset":
        """返回本进程复用的数据集实例，避免每录一集都重载全部 Parquet。"""
        if self._dataset is None:
            self._dataset = self._open_lerobot_dataset(height, width)
        SHAPE = tuple(self._dataset.features.get(LEROBOT_IMAGE_KEY, {}).get("shape", ()))
        if SHAPE != (height, width, 3):
            raise ValueError(f"腕部图像尺寸 {height}x{width} 与数据集已有 {SHAPE} 不一致")
        return self._dataset

    def _close_lerobot_dataset(self) -> None:
        """释放复用的数据集实例；writer 已在每集收尾时关闭。"""
        with self._lerobot_lock:
            self._dataset = None

    def _open_lerobot_dataset(self, height: int, width: int) -> "LeRobotDataset":
        """首次写入时打开已有数据集，不存在则按当前图像尺寸新建。"""
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        self._prepare_parquet_cache()
        ROOT = self.lerobot_root
        INFO_PATH = ROOT / "meta" / "info.json"
        if INFO_PATH.is_file():
            DATASET = LeRobotDataset(repo_id=LEROBOT_REPO_ID, root=ROOT)
            self._write_cache_marker()
            return DATASET
        if ROOT.exists():
            raise RuntimeError(f"{ROOT} 已存在但缺少 meta/info.json，请先清理该目录")
        return LeRobotDataset.create(
            repo_id=LEROBOT_REPO_ID,
            fps=LEROBOT_FPS,
            features=self._build_lerobot_features(height, width),
            root=ROOT,
            robot_type=LEROBOT_ROBOT_TYPE,
            use_videos=False,
        )

    def _dataset_signature(self) -> dict[str, Any]:
        """数据集当前指纹：集数、帧数与 episodes 元信息修改时间。"""
        INFO_PATH = self.lerobot_root / "meta" / "info.json"
        EPISODES_DIR = self.lerobot_root / "meta" / "episodes"
        if not INFO_PATH.is_file():
            return {}
        try:
            INFO = json.loads(INFO_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        return {
            "episodes": INFO.get("total_episodes"),
            "frames": INFO.get("total_frames"),
            "episodes_mtime": EPISODES_DIR.stat().st_mtime if EPISODES_DIR.exists() else 0.0,
        }

    def _prepare_parquet_cache(self) -> None:
        """加载前保证 Arrow 缓存只有一份：对得上就复用，对不上就删掉重建。"""
        if not HF_DATASETS_CACHE_DIR.is_dir():
            return

        SIGNATURE = self._dataset_signature()
        MARKER = HF_DATASETS_CACHE_DIR / CACHE_MARKER_NAME
        PARQUET_DIR = HF_DATASETS_CACHE_DIR / "parquet"
        try:
            CACHED = json.loads(MARKER.read_text(encoding="utf-8")) if MARKER.is_file() else None
        except (OSError, ValueError):
            CACHED = None
        if CACHED == SIGNATURE and PARQUET_DIR.is_dir() and any(PARQUET_DIR.iterdir()):
            print(f"[MonitorSimulate] 复用数据集缓存 {HF_DATASETS_CACHE_DIR}")
            return

        shutil.rmtree(HF_DATASETS_CACHE_DIR, ignore_errors=True)
        print(f"[MonitorSimulate] 数据集已变化，重建缓存 {HF_DATASETS_CACHE_DIR}")

    def _write_cache_marker(self) -> None:
        """加载成功后写下指纹，下次启动据此判断能否直接复用。"""
        try:
            MARKER = HF_DATASETS_CACHE_DIR / CACHE_MARKER_NAME
            MARKER.parent.mkdir(parents=True, exist_ok=True)
            MARKER.write_text(json.dumps(self._dataset_signature(), ensure_ascii=False), encoding="utf-8")
        except OSError as e:
            print(f"[MonitorSimulate] 缓存指纹写入失败: {e}")

    def _clear_parquet_cache(self) -> None:
        """进程退出/卸载时删除本实例的 Arrow 副本，避免多次启动累积多份。"""
        if not HF_DATASETS_CACHE_DIR.is_dir():
            return
        shutil.rmtree(HF_DATASETS_CACHE_DIR, ignore_errors=True)
        print(f"[MonitorSimulate] 已清理数据集缓存 {HF_DATASETS_CACHE_DIR}")

    def _install_exit_hooks(self) -> None:
        """正常退出走 atexit；被 IDE/命令行 kill 走 SIGTERM，两条路都要清缓存。"""
        atexit.register(self._clear_parquet_cache)
        if threading.current_thread() is not threading.main_thread():
            return
        try:
            signal.signal(signal.SIGTERM, self._on_terminate)
        except (ValueError, OSError) as e:
            print(f"[MonitorSimulate] SIGTERM 处理注册失败: {e}")

    def _on_terminate(self, signum: int, frame: Any) -> None:
        """收到 SIGTERM 先删缓存，再恢复默认行为退出，保证不留第二份。"""
        self._clear_parquet_cache()
        signal.signal(signum, signal.SIG_DFL)
        os.kill(os.getpid(), signum)

    @staticmethod
    def _build_lerobot_features(height: int, width: int) -> dict[str, dict]:
        """v3 features：图像用 (H, W, 3)，特权信息用非 observation.* 前缀。"""
        NAMES = list(LEROBOT_STATE_NAMES)
        return {
            LEROBOT_STATE_KEY: {"dtype": "float32", "shape": (len(NAMES),), "names": NAMES},
            LEROBOT_ACTION_KEY: {"dtype": "float32", "shape": (len(NAMES),), "names": NAMES},
            LEROBOT_IMAGE_KEY: {
                "dtype": "image",
                "shape": (height, width, 3),
                "names": ["height", "width", "channels"],
            },
            LEROBOT_CUBE_POS_KEY: {"dtype": "float32", "shape": (3,), "names": ["x", "y", "z"]},
            LEROBOT_CUBE_ROT_KEY: {"dtype": "float32", "shape": (4,), "names": ["qw", "qx", "qy", "qz"]},
        }

    @staticmethod
    def _state_vector(frame: dict[str, Any], gripper_max_mm: float) -> np.ndarray:
        """角度转弧度，夹爪归一化到 [0,1]（0=闭合，1=最大开口）。"""
        VALUES = [math.radians(float(ANGLE)) for ANGLE in frame["angles_deg"]]
        VALUES.append(float(frame["gripper_mm"]) / gripper_max_mm)
        return np.asarray(VALUES, dtype=np.float32)

    @staticmethod
    def _cube_vectors(frame: dict[str, Any]) -> tuple[np.ndarray, np.ndarray]:
        """方块位姿拆成 (3,) 位置 + (4,) 四元数；与 MuJoCo freejoint 一致。"""
        POSITION = np.asarray(frame["cube_pos"], dtype=np.float32).reshape(3)
        QUATERNION = np.asarray(frame["cube_rot"], dtype=np.float32).reshape(4)
        return POSITION, QUATERNION

    @staticmethod
    def _resolve_task(record: dict[str, Any]) -> str:
        """任务描述优先取 metadata["task"]，否则用默认抓取指令。"""
        return record["metadata"].get("task", LEROBOT_DEFAULT_TASK)

    @staticmethod
    def _load_image(wrist_jpeg: bytes) -> Any:
        """JPEG 字节转 RGB 图像。"""
        from PIL import Image

        with Image.open(io.BytesIO(wrist_jpeg)) as IMAGE:
            return IMAGE.convert("RGB")

    # ---- 数据集读取 ----
    def record_path(self, record_id: str, dataset: Optional[str] = None) -> dict[str, Any]:
        """返回一条记录在磁盘上的位置：数据集目录、parquet 文件、episode 编号，供网页「定位」展示。"""
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        ROOT = self.lerobot_root if dataset is None else _resolve_dataset_dir(dataset)
        if ROOT is None:
            raise KeyError(f"数据集 {dataset} 不存在")
        EPISODE_INDEX = self._episode_of(ROOT, record_id)

        with self._lerobot_lock:
            META = LeRobotDatasetMetadata(repo_id=LEROBOT_REPO_ID, root=ROOT)
            DATA_PATH = ROOT / META.get_data_file_path(int(EPISODE_INDEX))
        return {
            "dataset": ROOT.name,
            "dataset_root": str(ROOT),
            "episode_index": int(EPISODE_INDEX),
            "data_file": str(DATA_PATH),
        }

    def inspect_record(self, record_id: str, dataset: Optional[str] = None) -> dict[str, Any]:
        """逐帧返回画面与 state/action 数值，供网页核对「画面和动作是不是同一时刻」。"""
        import pandas as pd
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        from simulate.arm_simulate.arm_actor import GRIPPER_MAX_M

        ROOT = self.lerobot_root if dataset is None else _resolve_dataset_dir(dataset)
        if ROOT is None:
            raise KeyError(f"数据集 {dataset} 不存在")
        EPISODE_INDEX = self._episode_of(ROOT, record_id)
        with self._lerobot_lock:
            META = LeRobotDatasetMetadata(repo_id=LEROBOT_REPO_ID, root=ROOT)
            DATA_PATH = ROOT / META.get_data_file_path(int(EPISODE_INDEX))
            DATA = pd.read_parquet(DATA_PATH)
        ROWS = DATA[DATA["episode_index"] == int(EPISODE_INDEX)].sort_values("timestamp").to_dict("records")

        GRIPPER_MAX_MM = GRIPPER_MAX_M * 1000.0
        FRAMES: list[dict[str, Any]] = []
        for ROW in ROWS:
            STATE = np.asarray(ROW[LEROBOT_STATE_KEY], dtype=float).reshape(-1)
            ACTION = np.asarray(ROW[LEROBOT_ACTION_KEY], dtype=float).reshape(-1)
            FRAMES.append({
                "t": round(float(ROW["timestamp"]), 3),
                "state": [round(float(np.degrees(v)), 1) for v in STATE[:6]],
                "action": [round(float(np.degrees(v)), 1) for v in ACTION[:6]],
                "grip_state": round(float(STATE[6]) * GRIPPER_MAX_MM, 1),
                "grip_action": round(float(ACTION[6]) * GRIPPER_MAX_MM, 1),
                "img": base64.b64encode(self._shrink_jpeg(self._image_bytes(ROW.get(LEROBOT_IMAGE_KEY), ROOT))).decode("ascii"),
            })
        # 位置控制下 action[t] 应与 state[t+1] 基本重合，偏差大说明同一帧的图像与动作没对齐
        DIFF = [
            float(np.degrees(np.abs(np.asarray(FRAMES[T]["action"]) - np.asarray(FRAMES[T + 1]["state"]))).max())
            for T in range(len(FRAMES) - 1)
        ]
        return {
            "record_id": record_id,
            "dataset": ROOT.name,
            "episode_index": int(EPISODE_INDEX),
            "frames": FRAMES,
            "align_mean_deg": round(float(np.mean(DIFF)), 2) if DIFF else 0.0,
            "align_max_deg": round(float(np.max(DIFF)), 2) if DIFF else 0.0,
        }

    @staticmethod
    def _shrink_jpeg(raw: bytes, max_width: int = 480, quality: int = 70) -> bytes:
        """检查页用的缩略图：整集几十帧一起传给网页，原图太大拖慢渲染。"""
        if not raw:
            return b""
        try:
            import io

            from PIL import Image

            IMAGE = Image.open(io.BytesIO(raw)).convert("RGB")
            if IMAGE.width > max_width:
                IMAGE = IMAGE.resize((max_width, round(IMAGE.height * max_width / IMAGE.width)))
            BUFFER = io.BytesIO()
            IMAGE.save(BUFFER, format="JPEG", quality=quality)
            return BUFFER.getvalue()
        except Exception:
            return raw

    def _episode_of(self, root: Path, record_id: str) -> int:
        """按记录 id 找它在数据集里的 episode 编号（无索引时用 episode_000123 文件名）。"""
        ENTRY = self._read_dataset_index(root).get(record_id)
        if ENTRY is None and not record_id.startswith(EPISODE_PREFIX):
            raise KeyError(f"记录 {record_id} 不存在")
        EPISODE_INDEX = (ENTRY or {}).get("episode_index")
        if EPISODE_INDEX is None and record_id.startswith(EPISODE_PREFIX):
            EPISODE_INDEX = int(record_id.removeprefix(EPISODE_PREFIX))
        if EPISODE_INDEX is None:
            raise ValueError(f"记录 {record_id} 没有对应的数据集 episode")
        return int(EPISODE_INDEX)

    def _load_frames(
        self,
        episode_index: Optional[int],
        with_images: bool,
        root: Optional[Path] = None,
    ) -> list[dict[str, Any]]:
        """从数据集还原回放/导出所需的帧结构（弧度→角度，归一化→毫米）。"""
        ROOT = root if root is not None else self.lerobot_root
        if episode_index is None or not ROOT.is_dir():
            return []
        import pandas as pd
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        from simulate.arm_simulate.arm_actor import GRIPPER_MAX_M

        COLUMNS = [
            "episode_index",
            "timestamp",
            LEROBOT_STATE_KEY,
            LEROBOT_CUBE_POS_KEY,
            LEROBOT_CUBE_ROT_KEY,
        ]
        if with_images:
            COLUMNS.append(LEROBOT_IMAGE_KEY)

        with self._lerobot_lock:
            # 只读 meta 定位文件，不构造 LeRobotDataset，避免把全部 Parquet 载入 Arrow 缓存
            META = LeRobotDatasetMetadata(repo_id=LEROBOT_REPO_ID, root=ROOT)
            DATA_PATH = ROOT / META.get_data_file_path(episode_index)
            DATA = pd.read_parquet(DATA_PATH, columns=COLUMNS)
        ROWS = DATA[DATA["episode_index"] == episode_index].to_dict("records")

        GRIPPER_MAX_MM = GRIPPER_MAX_M * 1000.0
        FRAMES: list[dict[str, Any]] = []
        for ROW in ROWS:
            STATE = np.asarray(ROW[LEROBOT_STATE_KEY], dtype=float).reshape(-1)
            FRAME: dict[str, Any] = {
                "t": round(float(ROW["timestamp"]), 4),
                "angles_deg": [round(float(np.degrees(v)), 4) for v in STATE[:6]],
                "gripper_mm": round(float(STATE[6]) * GRIPPER_MAX_MM, 1),
                "cube_pos": [float(v) for v in np.asarray(ROW[LEROBOT_CUBE_POS_KEY]).reshape(-1)],
                "cube_rot": [float(v) for v in np.asarray(ROW[LEROBOT_CUBE_ROT_KEY]).reshape(-1)],
            }
            if with_images:
                FRAME["wrist_jpeg"] = self._image_bytes(ROW.get(LEROBOT_IMAGE_KEY), ROOT)
            FRAMES.append(FRAME)
        return FRAMES

    def _image_bytes(self, image: Any, root: Optional[Path] = None) -> bytes:
        """数据集里的图像列转回原始字节（优先内嵌 bytes，其次按 path 读）。"""
        if not isinstance(image, dict):
            return b""
        RAW = image.get("bytes")
        if RAW:
            return bytes(RAW)
        RELATIVE = image.get("path")
        if RELATIVE:
            IMAGE_PATH = (root if root is not None else self.lerobot_root) / str(RELATIVE)
            if IMAGE_PATH.is_file():
                return IMAGE_PATH.read_bytes()
        return b""
