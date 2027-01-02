from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Optional

from function.LogicSystem import LogicSystem
from simulate.config import POLICY_MODELS

if TYPE_CHECKING:
    from simulate.arm_simulate.arm_manager import ArmSimulateManager
    from simulate.grasp_simulate.grasp_simulate_manager import GraspSimulateManager

MOVE_STEP_M: float = 0.03  # 未指定距离时的默认步长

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
    """沿世界方向平移夹爪，保持当前姿态；位姿计算与 IK 都交给 ArmSimulateManager。"""
    UNIT = DIRECTION_VECTORS.get(direction)
    if UNIT is None:
        return {"ok": False, "reason": f"未知方向 {direction!r}，可用：{'/'.join(DIRECTION_VECTORS)}"}
    STEP = MOVE_STEP_M if distance_m is None else float(distance_m)
    if STEP <= 0:
        return {"ok": False, "reason": "distance_m 必须大于 0"}

    ARM = _arm()
    MOVED = ARM.move_tcp_offset([UNIT[i] * STEP for i in range(3)])
    if not MOVED.get("ok"):
        return {"ok": False, "reason": MOVED.get("reason", "IK 求解失败")}
    if stop_event.wait(MOVED["duration_s"] + 0.1):
        ARM.cancel_trajectory()  # 打断在途轨迹，避免停止后还在动
        return {"ok": False, "cancelled": True, "reason": "已停止"}
    return {"ok": True, "direction": direction, "distance_m": STEP}


def start_ik_simulate(
    stop_event: threading.Event,
    gripper_mm: Optional[float] = None,
    record: bool = False,
) -> dict[str, Any]:
    """先确认腕部视角能看见方块，再启动 IK 抓取流水线并等它结束。"""
    GRASP = _grasp()
    if not GRASP.cube_in_wrist_view()["visible"]:
        return {"ok": False, "reason": "第一人称画面里没有方块，先移动或重新扫描"}

    STARTED = GRASP.move_to_cube(gripper_mm, record=record)
    if not STARTED.get("ok"):
        return {"ok": False, "reason": STARTED.get("reason", "IK 抓取启动失败")}

    WAIT = GRASP.wait_grasp_done(stop_event)
    if not WAIT.get("ok"):
        return {"ok": False, "cancelled": WAIT.get("cancelled", False), "reason": WAIT.get("reason", "抓取失败")}
    return {"ok": True}


def start_act_grasp(
    stop_event: threading.Event,
    model: Optional[str] = None,
    checkpoint: Optional[str] = None,
    record: bool = False,
) -> dict[str, Any]:
    """用训练好的 ACT 策略闭环抓取；model 是配置里的模型枚举名，策略从腕部画面直接出动作。"""
    if model is not None and model not in POLICY_MODELS:
        return {"ok": False, "reason": f"未知模型 {model}，可选：{', '.join(POLICY_MODELS)}"}
    CHECKPOINT = POLICY_MODELS[model] if model else checkpoint
    GRASP = _grasp()
    # 训练数据的每个 episode 都从"腕部刚看见方块"的姿势开始，
    # 方块不在视野里就开跑，策略等于蒙眼，先拦掉。
    if not GRASP.cube_in_wrist_view()["visible"]:
        return {"ok": False, "reason": "第一人称画面里没有方块，先扫描或移动到能看见方块的位置"}

    RESULT = GRASP.grasp_with_policy(
        stop_event=stop_event,
        record=record,
        checkpoint=CHECKPOINT,
    )
    if not RESULT.get("ok"):
        return {
            "ok": False,
            "cancelled": RESULT.get("reason") == "已停止",
            "reason": RESULT.get("reason", "ACT 抓取失败"),
        }
    if not RESULT.get("grasp_success"):
        return {
            "ok": False,
            "grasp_success": False,
            "cube_lift_m": RESULT.get("cube_lift_m", 0.0),
            "reason": f"方块没有被夹起（抬升 {RESULT.get('cube_lift_m', 0.0)} 米）",
        }
    return {
        "ok": True,
        "grasp_success": True,
        "cube_lift_m": RESULT.get("cube_lift_m", 0.0),
        "tcp_distance_m": RESULT.get("tcp_distance_m"),
        "steps": RESULT.get("steps"),
        "checkpoint": RESULT.get("checkpoint"),
    }


def _arm() -> ArmSimulateManager:
    from simulate.arm_simulate.arm_manager import ArmSimulateManager

    return LogicSystem.getInstance().get(ArmSimulateManager)


def _grasp() -> GraspSimulateManager:
    from simulate.grasp_simulate.grasp_simulate_manager import GraspSimulateManager

    return LogicSystem.getInstance().get(GraspSimulateManager)
