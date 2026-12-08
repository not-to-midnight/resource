"""机械臂动作技能：方向微调 + 视觉确认后的 IK 抓取模拟。"""

from __future__ import annotations

import json
import re
import threading
from typing import TYPE_CHECKING, Any, Optional

from function.LogicSystem import LogicSystem
from function.TaskSystem import TaskSystem

if TYPE_CHECKING:
    from brain_controller.brain.brainActor import BrainActor
    from simulate.arm_simulate.arm_manager import ArmSimulateManager
    from simulate.grasp_simulate.grasp_simulate_manager import GraspSimulateManager

MOVE_STEP_M: float = 0.03  # 未指定距离时的默认步长
IK_TASK_NAME: str = "start_ik_simulate-run"  # 与技能名同名：f"{skill}-run"
WRIST_FRAME: str = "wrist"

VLM_SYSTEM_PROMPT: str = (
    "你是机械臂的视觉助手。看腕部相机画面，判断画面里有没有待抓取的方块。"
    "只做粗定位，不要估算坐标。只输出一个 JSON 对象，不要输出任何其他文字。"
)
VLM_USER_PROMPT: str = (
    '回答格式：{"visible": true/false, "zone": "left|center|right|none"}。'
    "visible 表示画面里是否出现方块；zone 是方块在画面的水平位置，没有则为 none。"
)
ZONES: tuple[str, ...] = ("left", "center", "right", "none")
JSON_PATTERN: re.Pattern[str] = re.compile(r"\{.*\}", re.DOTALL)

# 世界系方向单位向量：x 向前，y 向左，z 向上
DIRECTION_VECTORS: dict[str, tuple[float, float, float]] = {
    "forward": (1.0, 0.0, 0.0),
    "backward": (-1.0, 0.0, 0.0),
    "left": (0.0, 1.0, 0.0),
    "right": (0.0, -1.0, 0.0),
    "up": (0.0, 0.0, 1.0),
    "down": (0.0, 0.0, -1.0),
}


def move_arm(
    direction: str,
    stop_event: threading.Event,
    distance_m: Optional[float] = None,
) -> dict[str, Any]:
    """沿世界方向平移夹爪，保持当前姿态；转角交给 ArmSimulateManager 的 IK。"""
    UNIT = DIRECTION_VECTORS.get(direction)
    if UNIT is None:
        return {"ok": False, "reason": f"未知方向 {direction!r}，可用：{'/'.join(DIRECTION_VECTORS)}"}
    STEP = MOVE_STEP_M if distance_m is None else float(distance_m)
    if STEP <= 0:
        return {"ok": False, "reason": "distance_m 必须大于 0"}

    ARM = _arm()
    POSE = ARM.get_tcp_pose()
    TARGET = [POSE["pos"][i] + UNIT[i] * STEP for i in range(3)]
    MOVED = ARM.move_to_pose(TARGET, POSE["rot"])
    if not MOVED.get("ok"):
        return {"ok": False, "reason": MOVED.get("reason", "IK 求解失败")}
    if stop_event.wait(MOVED["duration_s"] + 0.1):
        ARM.cancel_trajectory()  # 打断在途轨迹，避免停止后还在动
        return {"ok": False, "cancelled": True, "reason": "已停止"}
    return {"ok": True, "pos": [round(v, 3) for v in TARGET]}


def start_ik_simulate(
    vision: BrainActor,
    stop_event: threading.Event,
    gripper_mm: Optional[float] = None,
    record: bool = False,
) -> dict[str, Any]:
    """先确认腕部画面里有方块，再启动 IK 抓取流水线并等它结束。"""
    ARM = _arm()
    FRAME = ARM.actor.get_frame(WRIST_FRAME)
    if not FRAME:
        return {"ok": False, "reason": "腕部相机没有画面"}
    VERDICT = _parse_verdict(vision.request(VLM_SYSTEM_PROMPT, VLM_USER_PROMPT, images=[FRAME]))
    if VERDICT is None or not VERDICT["visible"]:
        return {"ok": False, "reason": "第一人称画面里没有方块，先移动或重新扫描"}

    RESULT = _grasp().move_to_cube(gripper_mm, record=record)
    if not RESULT.get("ok"):
        return {"ok": False, "reason": RESULT.get("reason", "IK 抓取启动失败")}

    TASKS = TaskSystem.getInstance()
    HANDLE = None
    while not stop_event.is_set():
        try:
            HANDLE = TASKS.get_task_by_name(IK_TASK_NAME)
        except KeyError:
            HANDLE = None
        if HANDLE is not None and HANDLE.done:
            break
        stop_event.wait(0.05)

    if stop_event.is_set():
        TASKS.stop_task(IK_TASK_NAME, timeout_s=0)
        return {"ok": False, "cancelled": True, "reason": "已停止"}
    if not HANDLE.ok:
        return {"ok": False, "reason": HANDLE.error or "抓取线程异常"}
    return {"ok": bool(RESULT.get("ok", True)), "reason": RESULT.get("reason", "")}


def _arm() -> ArmSimulateManager:
    from simulate.arm_simulate.arm_manager import ArmSimulateManager

    return LogicSystem.getInstance().get(ArmSimulateManager)


def _grasp() -> GraspSimulateManager:
    from simulate.grasp_simulate.grasp_simulate_manager import GraspSimulateManager

    return LogicSystem.getInstance().get(GraspSimulateManager)


def _parse_verdict(reply: Optional[str]) -> Optional[dict[str, Any]]:
    """解析 VLM 回复；非 JSON、缺字段、字段类型不对都返回 None，绝不抛异常。"""
    if not reply:
        return None
    MATCH = JSON_PATTERN.search(reply)
    if MATCH is None:
        return None
    try:
        OBJ = json.loads(MATCH.group(0))
    except json.JSONDecodeError:
        return None
    if not isinstance(OBJ, dict) or not isinstance(OBJ.get("visible"), bool):
        return None
    ZONE = OBJ.get("zone")
    if ZONE not in ZONES:
        ZONE = "none"
    return {"visible": OBJ["visible"], "zone": ZONE}
