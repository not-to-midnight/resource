"""合并多个采集实例的数据集，并同步合并记录索引。

用法：
    python merge_datasets.py --output /data/lab416/robotdata/lerobot_merged \
        /data/lab416/robotdata/lerobot /data/lab416/robotdata/lerobot_ws1 ...

各实例写的是同一套 features，合并后 episode_index 会整体连续重排；
记录索引里的 episode_index 按同样的偏移重映射，记录 id 也重新顺序编号，
避免不同实例都从 _IK_motion_01 开始导致 id 冲突。
"""

import argparse
import json
from pathlib import Path

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

REPO_ID = "local/simulate_ik_motion"
INDEX_NAME = "simulate_records.json"
RECORD_PREFIX = "_IK_motion_"


def _load_index(root: Path) -> dict[str, dict]:
    path = root / "meta" / INDEX_NAME
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def merge(sources: list[Path], output: Path) -> None:
    DATASETS = [LeRobotDataset(REPO_ID, root=str(source)) for source in sources]
    MERGED = merge_datasets(DATASETS, output_repo_id=REPO_ID, output_dir=str(output))

    INDEX: dict[str, dict] = {}
    OFFSET = 0
    SEQ = 1
    for DATASET, SOURCE in zip(DATASETS, sources):
        for ENTRY in _load_index(SOURCE).values():
            EPISODE_INDEX = ENTRY.get("episode_index")
            if EPISODE_INDEX is None:
                continue
            ENTRY["episode_index"] = OFFSET + EPISODE_INDEX
            INDEX[f"{RECORD_PREFIX}{SEQ:02d}"] = ENTRY
            SEQ += 1
        OFFSET += DATASET.meta.total_episodes

    if INDEX:
        TARGET = output / "meta" / INDEX_NAME
        TARGET.write_text(json.dumps(INDEX, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"合并完成：{MERGED.meta.total_episodes} 集 / {MERGED.meta.total_frames} 帧，"
        f"索引 {len(INDEX)} 条 → {output}"
    )


def main() -> None:
    PARSER = argparse.ArgumentParser(description="合并多个实例的 LeRobot 数据集与记录索引")
    PARSER.add_argument("sources", nargs="+", type=Path, help="各实例的数据集目录（含 meta/data 的 lerobot 目录）")
    PARSER.add_argument("--output", type=Path, required=True, help="合并后的输出目录，必须不存在")
    ARGS = PARSER.parse_args()
    merge([Path(source) for source in ARGS.sources], ARGS.output)


if __name__ == "__main__":
    main()
