"""数据集检查工具：把某一集的腕部画面与关节/动作数值逐帧摆在一起，肉眼核对是否对齐。

用法（在 script/ 目录下）：
    python tools/inspect_episode.py --dataset lerobot_v3a_merged --episode 0
    python tools/inspect_episode.py --dataset lerobot_v3a_merged --episode 0 --out /home/lab416/resource/dataset_inspect

输出一个自包含的 HTML：拖动滑块逐帧看画面，右侧同时显示该帧的 state / action /
夹爪开度 / 方块位姿，并给出「action[t] 与 state[t+1] 的逐关节偏差」统计。
偏差很小说明数据集里图像时刻与动作是同一帧、且动作就是下一帧的实际姿态，数据是对齐的。
"""

import argparse
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path("/data/lab416/robotdata")
STATE_KEY = "observation.state"
ACTION_KEY = "action"
IMAGE_KEY = "observation.images.wrist"
CUBE_POS_KEY = "privileged.cube_pos"
CUBE_ROT_KEY = "privileged.cube_rot"
JOINT_NAMES = ["j1", "j2", "j3", "j4", "j5", "j6"]
GRIPPER_MAX_MM = 40.0  # 与训练数据归一化同一基准


def resolve_root(dataset: str) -> Path:
    """数据集目录可能是扁平结构，也可能多包一层 lerobot/。"""
    ROOT = DATA_ROOT / dataset
    if (ROOT / "meta" / "info.json").is_file():
        return ROOT
    if (ROOT / "lerobot" / "meta" / "info.json").is_file():
        return ROOT / "lerobot"
    raise SystemExit(f"{dataset} 不是 LeRobot 数据集目录")


def load_episode(root: Path, episode: int) -> pd.DataFrame:
    """只读定位到该集所在 parquet，不构造 LeRobotDataset，避免生成缓存。"""
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

    META = LeRobotDatasetMetadata(repo_id="local/simulate_ik_motion", root=root)
    PATH = root / META.get_data_file_path(episode)
    DATA = pd.read_parquet(PATH)
    EPISODE = DATA[DATA["episode_index"] == episode].sort_values("timestamp").reset_index(drop=True)
    if EPISODE.empty:
        raise SystemExit(f"{root} 里没有 episode {episode}")
    return EPISODE


def image_bytes(image: object, root: Path) -> bytes:
    """图像列优先取内嵌 bytes，其次按相对 path 读文件。"""
    if not isinstance(image, dict):
        return b""
    if image.get("bytes"):
        return bytes(image["bytes"])
    PATH = root / str(image.get("path", ""))
    return PATH.read_bytes() if PATH.is_file() else b""


def degrees(values: object) -> list[float]:
    return [round(math.degrees(float(v)), 1) for v in np.asarray(values, dtype=float).reshape(-1)[:6]]


def build_html(dataset: str, episode: int, rows: pd.DataFrame, root: Path) -> tuple[str, dict]:
    """拼 HTML，同时算「动作 vs 下一帧状态」的偏差统计。"""
    STATES = [np.asarray(v, dtype=float).reshape(-1) for v in rows[STATE_KEY]]
    ACTIONS = [np.asarray(v, dtype=float).reshape(-1) for v in rows[ACTION_KEY]]
    FRAMES = []
    for INDEX, ROW in enumerate(rows.to_dict("records")):
        STATE = STATES[INDEX]
        ACTION = ACTIONS[INDEX]
        FRAMES.append({
            "i": INDEX,
            "t": round(float(ROW["timestamp"]), 3),
            "state": degrees(STATE),
            "action": degrees(ACTION),
            "grip_state": round(float(STATE[6]) * GRIPPER_MAX_MM, 1),
            "grip_action": round(float(ACTION[6]) * GRIPPER_MAX_MM, 1),
            "cube_pos": [round(float(v), 4) for v in np.asarray(ROW[CUBE_POS_KEY], dtype=float).reshape(-1)],
            "img": base64.b64encode(image_bytes(ROW.get(IMAGE_KEY), root)).decode("ascii"),
        })

    # 动作序列若与状态序列同步，action[t] 应该≈state[t+1]（位置控制，1/30 秒内跟上）
    DELTAS = np.array([np.degrees(np.abs(ACTIONS[t][:6] - STATES[t + 1][:6])) for t in range(len(STATES) - 1)])
    STATS = {
        "frames": len(FRAMES),
        "action_vs_next_state_mean_deg": round(float(DELTAS.mean()), 2),
        "action_vs_next_state_max_deg": round(float(DELTAS.max()), 2),
        "action_vs_next_state_p95_deg": round(float(np.percentile(DELTAS, 95)), 2),
        "per_joint_mean_deg": [round(float(v), 2) for v in DELTAS.mean(axis=0)],
        "gripper_close_frame": next((F["i"] for F in FRAMES if F["grip_action"] < 30.0), None),
    }

    PAYLOAD = json.dumps(FRAMES, ensure_ascii=False)
    HTML = f"""<!DOCTYPE html>
<html lang="zh-CN"><head><meta charset="UTF-8">
<title>{dataset} episode {episode} 数据检查</title>
<style>
body {{ background:#111; color:#eee; font-family:sans-serif; margin:0; padding:14px; }}
.wrap {{ display:flex; gap:16px; align-items:flex-start; flex-wrap:wrap; }}
.panel {{ background:#1b1b1b; border:1px solid #333; border-radius:8px; padding:12px; min-width:260px; }}
img {{ width:560px; max-width:100%; border:1px solid #444; }}
table {{ border-collapse:collapse; font-size:13px; font-family:monospace; }}
td,th {{ padding:2px 8px; border-bottom:1px solid #2a2a2a; text-align:right; }}
th {{ color:#9cdcfe; text-align:left; }}
.muted {{ color:#999; font-size:12px; }}
input[type=range] {{ width:100%; }}
.k {{ color:#b5cea8; }}
</style></head><body>
<h3 style="margin:0 0 10px">{dataset} · episode {episode} · 共 {len(FRAMES)} 帧</h3>
<div class="wrap">
  <div class="panel">
    <input id="slider" type="range" min="0" max="{len(FRAMES) - 1}" value="0">
    <div id="frameinfo" class="muted"></div>
    <img id="shot" alt="wrist">
  </div>
  <div class="panel">
    <table id="numbers"></table>
    <div class="muted" style="margin-top:8px">
      action[t] 与 state[t+1] 偏差：均值 {STATS['action_vs_next_state_mean_deg']}°，
      95分位 {STATS['action_vs_next_state_p95_deg']}°，最大 {STATS['action_vs_next_state_max_deg']}°<br>
      逐关节均值：{', '.join(f'{n}={v}°' for n, v in zip(JOINT_NAMES, STATS['per_joint_mean_deg']))}<br>
      首次夹紧（目标开口&lt;30mm）帧：{STATS['gripper_close_frame']}
    </div>
  </div>
</div>
<script>
const FRAMES = {PAYLOAD};
const slider = document.getElementById('slider');
const shot = document.getElementById('shot');
const info = document.getElementById('frameinfo');
const table = document.getElementById('numbers');
function render(i) {{
  const f = FRAMES[i];
  shot.src = 'data:image/jpeg;base64,' + f.img;
  info.textContent = `第 ${{i}} 帧 · t=${{f.t}}s`;
  const rows = [['', 'state', 'action']];
  for (let j = 0; j < 6; j++) rows.push(['j' + (j + 1), f.state[j] + '°', f.action[j] + '°']);
  rows.push(['夹爪', f.grip_state + 'mm', f.grip_action + 'mm']);
  rows.push(['方块', f.cube_pos.map(v => v.toFixed(3)).join(', '), '']);
  table.innerHTML = rows.map((r, k) => '<tr>' + r.map((c, m) =>
    (k === 0 || m === 0) ? `<th>${{c}}</th>` : `<td>${{c}}</td>`).join('') + '</tr>').join('');
}}
slider.oninput = e => render(Number(e.target.value));
document.onkeydown = e => {{
  if (e.key === 'ArrowLeft') {{ slider.value = Math.max(0, +slider.value - 1); render(+slider.value); }}
  if (e.key === 'ArrowRight') {{ slider.value = Math.min(FRAMES.length - 1, +slider.value + 1); render(+slider.value); }}
}};
render(0);
</script></body></html>"""
    return HTML, STATS


def main() -> None:
    PARSER = argparse.ArgumentParser(description="检查一集数据的画面与动作是否一致")
    PARSER.add_argument("--dataset", required=True, help="数据集目录名，如 lerobot_v3a_merged")
    PARSER.add_argument("--episode", type=int, default=0, help="第几集，默认 0")
    PARSER.add_argument("--out", default="/home/lab416/resource/dataset_inspect", help="HTML 输出目录")
    ARGS = PARSER.parse_args()

    ROOT = resolve_root(ARGS.dataset)
    ROWS = load_episode(ROOT, ARGS.episode)
    HTML, STATS = build_html(ARGS.dataset, ARGS.episode, ROWS, ROOT)

    OUT_DIR = Path(ARGS.out)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT = OUT_DIR / f"{ARGS.dataset}_ep{ARGS.episode:03d}.html"
    OUT.write_text(HTML, encoding="utf-8")
    print(json.dumps({"html": str(OUT), **STATS}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
