"""LeRobotDataset 双写的最小验证：假数据录 2 条 record，再真实加载并打印样本。

运行（需要装了 lerobot 的环境）：
    /home/lab416/anaconda3/envs/act_env/bin/python verify_lerobot_record.py
"""

import io
import json
import os
import sys
import tempfile
from pathlib import Path

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from PIL import Image

from simulate.monitor_simulate.monitor_simulate_manager import (
    LEROBOT_EPISODE_META,
    LEROBOT_REPO_ID,
    MonitorSimulateManager,
)

FRAME_COUNT = 8


def make_jpeg(index: int) -> bytes:
    """生成一帧可解码的假腕部画面（颜色随帧号变化）。"""
    image = Image.new("RGB", (64, 48), (index * 8 % 255, 40, 200 - index * 8 % 255))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG")
    return buffer.getvalue()


def record_episode(
    monitor: MonitorSimulateManager,
    metadata: dict,
    result: dict,
    status: str,
) -> str:
    """录一条：每帧角度/夹爪递增，动作对齐由 finish_record 统一转换。"""
    record_id = monitor.start_record(metadata)
    for index in range(FRAME_COUNT):
        frame = {
            "t": 1000.0 + index / 30.0,
            "angles_deg": [float(index + joint * 10) for joint in range(6)],
            "gripper_mm": 0.0 if index < FRAME_COUNT // 2 else 20.0,
            "cube_pos": [0.2, -0.15, 0.012],
            "cube_rot": [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
        }
        monitor.record_frame(record_id, frame, make_jpeg(index))
    monitor.finish_record(record_id, status, result)
    return record_id


def main() -> None:
    workspace = Path(tempfile.mkdtemp(prefix="lerobot_verify_"))
    monitor = MonitorSimulateManager()
    monitor._storage_dir = workspace  # 验证用临时目录，避免污染 records/
    monitor.init(lerobot=True)

    first_id = record_episode(
        monitor,
        {"kind": "grasp", "stages": ["hover", "descend", "close", "lift"], "task": "grasp the cube"},
        {"ok": True},
        "completed",
    )
    second_id = record_episode(
        monitor,
        {"kind": "grasp", "stages": ["hover", "descend", "close", "lift"], "task": "grasp the cube"},
        {"ok": False, "reason": "IK 不可达"},
        "failed",
    )
    print(f"已录制: {first_id}, {second_id}")

    root = monitor.lerobot_root
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    dataset = LeRobotDataset(repo_id=LEROBOT_REPO_ID, root=root)
    print(f"数据集路径: {root}")
    print(f"episodes={dataset.num_episodes} frames={dataset.num_frames} fps={dataset.fps}")

    sample = dataset[0]
    for key in ("observation.state", "action", "observation.images.wrist"):
        value = sample[key]
        print(f"  {key}: type={type(value).__name__} shape={tuple(value.shape)} dtype={value.dtype}")
    print(f"  state={sample['observation.state'].tolist()}")

    meta_path = root / "meta" / LEROBOT_EPISODE_META
    print("episode 附加信息:", json.dumps(json.loads(meta_path.read_text()), ensure_ascii=False))


if __name__ == "__main__":
    main()
