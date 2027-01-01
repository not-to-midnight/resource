"""视觉搜索技能：判断方式按运行模式分流，扫描流程本身在 GraspSimulateManager。

sim  → 几何投影（manager 内实现，可用方块真值）；
real → VLM 看腕部画面。
本层只负责 VLM 调用与模式选择，不重复实现扫描/视锥逻辑。
"""

from __future__ import annotations

import json
import re
import threading
from typing import TYPE_CHECKING, Any, Callable, Optional

from brain_controller.brain.brainConfig import ROBOT_MODE
from function.LogicSystem import LogicSystem

if TYPE_CHECKING:
    from brain_controller.brain.brainActor import BrainActor
    from simulate.grasp_simulate.grasp_simulate_manager import GraspSimulateManager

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


def scan_for_cube(vision: BrainActor, stop_event: threading.Event) -> dict[str, Any]:
    """转给 GraspSimulateManager 执行整套扫描；真机时每次判断走 VLM。"""
    return _grasp().scan_for_cube(stop_event, _check_visible(vision))


def _check_visible(vision: BrainActor) -> Callable[[], dict[str, Any]]:
    """给管理器用的单次判断回调。"""
    if ROBOT_MODE == "sim":
        return lambda: _grasp().cube_in_wrist_view()
    return lambda: _vlm_verdict(vision)


def _vlm_verdict(vision: BrainActor) -> dict[str, Any]:
    """真机路径：抓一帧腕部画面交给 VLM，解析失败/空帧一律当作没看见。"""
    FRAME = _arm().actor.get_frame(WRIST_FRAME)
    if not FRAME:
        return {"visible": False, "zone": "none"}
    PARSED = _parse_verdict(vision.request(VLM_SYSTEM_PROMPT, VLM_USER_PROMPT, images=[FRAME]))
    if PARSED is None or not PARSED["visible"]:
        return {"visible": False, "zone": "none"}
    return PARSED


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


def _arm() -> Any:
    from simulate.arm_simulate.arm_manager import ArmSimulateManager

    return LogicSystem.getInstance().get(ArmSimulateManager)


def _grasp() -> GraspSimulateManager:
    from simulate.grasp_simulate.grasp_simulate_manager import GraspSimulateManager

    return LogicSystem.getInstance().get(GraspSimulateManager)
