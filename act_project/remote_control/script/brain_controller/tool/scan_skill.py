"""视觉搜索：腕部相机逐构型扫描 + VLM 粗分类。

搜索过程只用腕部画面和关节角，不读仿真特权真值（get_cube_state），
为迁到真机做准备。VLM 只回答“看不看得见 / 大致在画面哪一侧”，
精确位置靠记下看到方块时的关节角——位置靠关节角记住，不靠图像记忆。
"""

from __future__ import annotations

import json
import math
import re
import threading
from typing import TYPE_CHECKING, Any, Optional

from function.LogicSystem import LogicSystem

if TYPE_CHECKING:
    from brain_controller.brain.brainActor import BrainActor
    from simulate.arm_simulate.arm_manager import ArmSimulateManager

# 扫描构型：6 个关节角度（度），腕部相机朝向不同方向。
# 腕部相机 fovy=84°（水平约 100°），相邻构型仅差 20°~40°，视野重叠充足。
# 前 5 个是近景俯视（俯角约 68°），覆盖坑底与近处地面；
# 中 3 个是远景斜视（俯角约 30°），覆盖台阶与外圈；
# 最后一个是初始观察位：腕部朝下看正前方，作为抓取前确认位。
SCAN_POSES: list[list[float]] = [
    [-60.0, -40.0, -40.0, 0.0, 20.0, 0.0],
    [-30.0, -40.0, -40.0, 0.0, 20.0, 0.0],
    [0.0, -40.0, -40.0, 0.0, 20.0, 0.0],
    [30.0, -40.0, -40.0, 0.0, 20.0, 0.0],
    [60.0, -40.0, -40.0, 0.0, 20.0, 0.0],
    [60.0, -40.0, -60.0, 0.0, 60.0, 0.0],
    [30.0, -40.0, -60.0, 0.0, 60.0, 0.0],
    [0.0, -40.0, -60.0, 0.0, 60.0, 0.0],
    [0.0, -20.0, -60.0, 0.0, 20.0, 0.0],
]

SCAN_SETTLE_S: float = 0.2  # 轨迹结束后多等一会儿，让渲染线程产出稳定画面
EYE_FRAME: str = "wrist"

VLM_SYSTEM_PROMPT: str = (
    "你是机械臂的视觉助手。看腕部相机画面，判断画面里有没有待抓取的方块。"
    "只做粗定位，不要估算坐标。只输出一个 JSON 对象，不要输出任何其他文字。"
)
VLM_USER_PROMPT: str = (
    '回答格式：{"visible": true/false, "zone": "left|center|right|none"}。'
    "visible 表示画面里是否出现方块；zone 是方块在画面的水平位置，没有则为 none。"
)
ZONES: tuple[str, ...] = ("left", "center", "right", "none")

# 从 VLM 回复里抠出第一个 JSON 对象，容忍 ```json 围栏和前后废话
JSON_PATTERN: re.Pattern[str] = re.compile(r"\{.*\}", re.DOTALL)


def scan_for_cube(vision: BrainActor, stop_event: threading.Event) -> dict[str, Any]:
    """依次转到每个扫描构型，拍一张腕部画面交给 VLM 判断，找到即返回。"""
    ARM = _arm()
    try:
        for INDEX, POSE in enumerate(SCAN_POSES):
            if stop_event.is_set():
                return _cancelled(INDEX)

            MOVED = ARM.move_to_joints(POSE)
            if not MOVED.get("ok"):
                return {"ok": False, "found": False, "scanned": INDEX, "reason": MOVED.get("reason", "关节移动失败")}
            if stop_event.wait(MOVED["duration_s"] + SCAN_SETTLE_S):
                ARM.cancel_trajectory()  # 打断在途轨迹，避免停止后还在转
                return _cancelled(INDEX)

            FRAME = ARM.actor.get_frame(EYE_FRAME)
            if not FRAME:  # 渲染线程没跑，这一格没有画面可看
                continue

            REPLY = vision.request(VLM_SYSTEM_PROMPT, VLM_USER_PROMPT, images=[FRAME])
            VERDICT = _parse_verdict(REPLY)
            if VERDICT is None or not VERDICT["visible"]:
                continue

            return {
                "ok": True,
                "found": True,
                "index": INDEX,
                "qpos": _current_qpos_deg(ARM.actor),
                "zone": VERDICT["zone"],
                "scanned": INDEX + 1,
            }
        return {"ok": True, "found": False, "scanned": len(SCAN_POSES)}
    finally:
        ARM.cancel_trajectory()  # 异常/提前返回时别留下还在转的轨迹


def _arm() -> ArmSimulateManager:
    """机械臂业务管理器由 LogicSystem 统一持有，这里按需取，不靠传参。"""
    from simulate.arm_simulate.arm_manager import ArmSimulateManager

    return LogicSystem.getInstance().get(ArmSimulateManager)


def _current_qpos_deg(actor: Any) -> list[float]:
    """当前 6 关节角，统一换成度。"""
    return [round(math.degrees(v), 1) for v in actor.get_arm_qpos()]


def _cancelled(scanned: int) -> dict[str, Any]:
    return {
        "ok": False,
        "found": False,
        "cancelled": True,
        "scanned": scanned,
        "reason": "扫描被取消",
    }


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
