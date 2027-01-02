"""固定位方案流水线：并行采集 → 合并 → 按数据量抽样训练。

用法（在 script/ 目录下）：
    python tools/fixed_pipeline.py collect --instances 8 --target 1200
    python tools/fixed_pipeline.py merge
    python tools/fixed_pipeline.py train --counts 400 800 1200 --parallel 2

采集实例 = SIM_PROGRAM=fixed + SIM_INSTANCE=1..N，各自写 lerobot_fixed_ws{i}；
只统计 grasp_success=True 的记录，达到目标后停掉本项目起的进程，不碰别人的进程。
"""

import argparse
import json
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

DATA_ROOT = Path("/data/lab416/robotdata")
TRAIN_ROOT = DATA_ROOT / "train_output"
SCRIPT_DIR = Path(__file__).resolve().parent.parent
PYTHON = "/home/lab416/anaconda3/envs/act_env/bin/python"
DATASET_TAG = "fixed"
MERGED_DIR = DATA_ROOT / f"lerobot_{DATASET_TAG}_merged"
SUBSET_DIR = TRAIN_ROOT / "fixed_subsets"
SEED = 1000  # 抽子集与训练共用，保证三版数据严格包含关系


def index_path(instance: int) -> Path:
    return DATA_ROOT / f"lerobot_{DATASET_TAG}_ws{instance}" / "lerobot" / "meta" / "simulate_records.json"


def success_episodes(instance: int) -> list[int]:
    """某一实例里已成功落盘的 episode 编号。"""
    PATH = index_path(instance)
    if not PATH.is_file():
        return []
    try:
        INDEX = json.loads(PATH.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    return [
        int(ENTRY["episode_index"])
        for ENTRY in INDEX.values()
        if ENTRY.get("episode_index") is not None and ENTRY.get("result", {}).get("grasp_success")
    ]


def collect(instances: int, target: int) -> None:
    """并行启动采集实例，成功集数达标后停止；失败样本留在数据集里由训练侧过滤。"""
    PROCS: list[subprocess.Popen] = []
    LOGS: list[Path] = []
    ENV = dict(os.environ)
    ENV.update({
        "SIM_PROGRAM": DATASET_TAG,
        "SIM_DATASET_TAG": DATASET_TAG,
        "MUJOCO_GL": "osmesa",
        "LD_PRELOAD": "/usr/lib/x86_64-linux-gnu/libstdc++.so.6",
        "HF_HOME": str(DATA_ROOT / "huggingcache"),
        "HF_HUB_CACHE": str(DATA_ROOT / "huggingcache" / "hub"),
    })
    try:
        for ID in range(1, instances + 1):
            CHILD_ENV = dict(ENV, SIM_INSTANCE=str(ID))
            LOG = Path(f"/tmp/fixed_ws{ID}.log")
            LOGS.append(LOG)
            PROCS.append(subprocess.Popen(
                [PYTHON, "-u", "function/startboot.py"],
                cwd=str(SCRIPT_DIR),
                env=CHILD_ENV,
                stdout=LOG.open("wb"),
                stderr=subprocess.STDOUT,
                start_new_session=True,  # 独立进程组，停的时候只杀自己起的这些
            ))
            print(f"[collect] 实例 {ID} 启动 pid={PROCS[-1].pid} 端口={8080 + ID} 日志={LOG}")
            time.sleep(3)  # 错开启动，避免同时抢 CPU 初始化

        DEADLINE = time.monotonic() + 6 * 3600
        while True:
            COUNTS = [len(success_episodes(ID)) for ID in range(1, instances + 1)]
            TOTAL = sum(COUNTS)
            ALIVE = sum(1 for P in PROCS if P.poll() is None)
            print(f"[collect] 成功集数 {TOTAL}/{target}  各实例 {COUNTS}  存活 {ALIVE}/{instances}", flush=True)
            if TOTAL >= target or ALIVE == 0 or time.monotonic() > DEADLINE:
                break
            time.sleep(30)
    finally:
        for P in PROCS:
            if P.poll() is not None:
                continue
            try:
                os.killpg(os.getpgid(P.pid), signal.SIGINT)  # 让 startboot 走正常退出，刷新数据集
            except ProcessLookupError:
                continue
        for P in PROCS:
            try:
                P.wait(timeout=60)
            except subprocess.TimeoutExpired:
                os.killpg(os.getpgid(P.pid), signal.SIGKILL)
    print("[collect] 已停止全部采集实例")


def merge() -> Path:
    """合并各实例数据集；输出目录必须不存在，已存在则直接复用。"""
    if MERGED_DIR.is_dir() and (MERGED_DIR / "meta" / "info.json").is_file():
        print(f"[merge] 已存在，直接复用：{MERGED_DIR}")
        return MERGED_DIR
    SOURCES = [
        DATA_ROOT / f"lerobot_{DATASET_TAG}_ws{ID}" / "lerobot"
        for ID in range(1, 13)
        if (DATA_ROOT / f"lerobot_{DATASET_TAG}_ws{ID}" / "lerobot" / "meta" / "info.json").is_file()
    ]
    if not SOURCES:
        raise SystemExit("没有找到任何 lerobot_fixed_ws* 数据集")
    CMD = [PYTHON, "simulate/monitor_simulate/merge_datasets.py", "--output", str(MERGED_DIR), *map(str, SOURCES)]
    print(f"[merge] {' '.join(CMD)}")
    subprocess.run(CMD, cwd=str(SCRIPT_DIR), check=True)
    return MERGED_DIR


def merged_success_episodes() -> list[int]:
    """合并数据集里成功的 episode 编号（索引已按合并偏移重映射）。"""
    PATH = MERGED_DIR / "meta" / "simulate_records.json"
    INDEX = json.loads(PATH.read_text(encoding="utf-8"))
    return sorted(
        int(ENTRY["episode_index"])
        for ENTRY in INDEX.values()
        if ENTRY.get("episode_index") is not None and ENTRY.get("result", {}).get("grasp_success")
    )


def train(counts: list[int], parallel: int, steps: int) -> None:
    """按数据量随机抽子集，逐个训练；同时最多 parallel 个训练进程。"""
    EPISODES = merged_success_episodes()
    print(f"[train] 成功集数 {len(EPISODES)}，抽子集 {counts}")
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    JOBS: list[tuple[str, list[str]]] = []
    for COUNT in counts:
        if COUNT > len(EPISODES):
            print(f"[train] 跳过 {COUNT}：成功集数只有 {len(EPISODES)}")
            continue
        PICKED = sorted(random.Random(SEED).sample(EPISODES, COUNT))
        LIST_FILE = SUBSET_DIR / f"episodes_{COUNT}.txt"
        LIST_FILE.write_text("\n".join(map(str, PICKED)), encoding="utf-8")
        NAME = f"act_c{COUNT}"
        OUT = TRAIN_ROOT / NAME
        if (OUT / "checkpoints" / f"{steps:06d}" / "pretrained_model").is_dir():
            print(f"[train] {NAME} 已完成，跳过")
            continue
        CMD = [
            "lerobot-train",
            f"--dataset.repo_id=local/simulate_ik_motion",
            f"--dataset.root={MERGED_DIR}",
            f"--dataset.episodes={LIST_FILE}",
            "--policy.type=act",
            "--policy.chunk_size=50",
            "--policy.device=cuda",
            "--policy.push_to_hub=false",
            "--batch_size=16",
            "--num_workers=20",
            f"--steps={steps}",
            "--save_freq=5000",
            f"--seed={SEED}",
            f"--output_dir={OUT}",
            "--wandb.enable=false",
        ]
        JOBS.append((NAME, CMD))

    ENV = dict(os.environ, HF_HOME=str(DATA_ROOT / "huggingcache"), PYTHONPATH=str(SCRIPT_DIR))
    RUNNING: list[subprocess.Popen] = []
    for NAME, CMD in JOBS:
        while True:
            RUNNING = [P for P in RUNNING if P.poll() is None]
            if len(RUNNING) >= parallel:
                time.sleep(20)
                continue
            DEVICE = pick_device()
            if DEVICE is None:  # 显卡被别的任务占着就先等，避免抢别人显存
                print("[train] 暂无空闲显卡，等待 60s")
                time.sleep(60)
                continue
            LOG = Path(f"/tmp/train_{NAME}.log")
            print(f"[train] 启动 {NAME} 于 GPU{DEVICE} → {LOG}")
            RUNNING.append(subprocess.Popen(
                CMD,
                cwd=str(SCRIPT_DIR),
                env=dict(ENV, CUDA_VISIBLE_DEVICES=str(DEVICE)),
                stdout=LOG.open("wb"),
                stderr=subprocess.STDOUT,
            ))
            break
    for P in RUNNING:
        P.wait()
    print("[train] 全部训练结束")


def pick_device(min_free_gb: float = 12.0) -> int | None:
    """挑显存最空闲的一张卡；要求至少 min_free_gb，避免把别人的任务挤爆。"""
    import torch

    BEST, BEST_FREE = None, 0.0
    for INDEX in range(torch.cuda.device_count()):
        FREE, _ = torch.cuda.mem_get_info(INDEX)
        if FREE / 1e9 > BEST_FREE:
            BEST, BEST_FREE = INDEX, FREE / 1e9
    return BEST if BEST_FREE >= min_free_gb else None


def main() -> None:
    PARSER = argparse.ArgumentParser(description="固定位方案：并行采集 / 合并 / 分数据量训练")
    SUB = PARSER.add_subparsers(dest="stage", required=True)
    P_COLLECT = SUB.add_parser("collect")
    P_COLLECT.add_argument("--instances", type=int, default=8)
    P_COLLECT.add_argument("--target", type=int, default=1200, help="目标成功集数")
    SUB.add_parser("merge")
    P_TRAIN = SUB.add_parser("train")
    P_TRAIN.add_argument("--counts", type=int, nargs="+", default=[400, 800, 1200])
    P_TRAIN.add_argument("--parallel", type=int, default=2)
    P_TRAIN.add_argument("--steps", type=int, default=20000)
    ARGS = PARSER.parse_args()

    if ARGS.stage == "collect":
        collect(ARGS.instances, ARGS.target)
    elif ARGS.stage == "merge":
        merge()
    else:
        train(ARGS.counts, ARGS.parallel, ARGS.steps)


if __name__ == "__main__":
    main()
