from __future__ import annotations

import threading
from typing import TYPE_CHECKING, Any, Callable, Optional

from brain_controller.tool.arm_skill import move_arm, start_act_grasp, start_ik_simulate
from brain_controller.tool.scan_skill import scan_for_cube
from simulate.config import POLICY_MODELS

if TYPE_CHECKING:
    from brain_controller.brain.brainActor import BrainActor


class SkillSpec:
    """一条技能注册记录：LLM 看到的名字、描述、参数说明，以及真正的执行函数。"""

    def __init__(
        self,
        name: str,
        description: str,
        parameters: dict[str, str],
        handler: Callable[..., dict[str, Any]],
        requires_idle_arm: bool = True,
        requires_wait: bool = True,
        choices: Optional[dict[str, list[str]]] = None,
    ) -> None:
        self.name: str = name
        self.description: str = description
        self.parameters: dict[str, str] = parameters
        self.handler: Callable[..., dict[str, Any]] = handler
        self.requires_idle_arm: bool = requires_idle_arm
        self.requires_wait: bool = requires_wait  # False = 同步技能，调完即结束，不用等后台任务
        # 有枚举值的参数：网页把这些参数渲染成下拉框，避免手输错名字
        self.choices: dict[str, list[str]] = choices or {}


class SkillRegistry:
    """技能白名单。prompt 里的技能清单和参数校验都从同一张表生成，不会漂移。"""

    def __init__(self) -> None:
        self._skills: dict[str, SkillSpec] = {}

    # ---------- 其他 ----------
    def register(self, spec: SkillSpec) -> None:
        assert spec.name not in self._skills, f"技能重复注册: {spec.name}"
        self._skills[spec.name] = spec

    def get(self, name: str) -> Optional[SkillSpec]:
        """不在白名单返回 None，由调用方决定怎么处理（LLM 输出不可信，不用 raise）。"""
        return self._skills.get(name)

    def describe_for_prompt(self) -> str:
        """拼进 prompt 的技能清单；枚举参数直接列出可选值，省得模型瞎猜。"""
        LINES: list[str] = []
        for spec in self._skills.values():
            PARAMS: list[str] = []
            for key, desc in spec.parameters.items():
                OPTIONS = spec.choices.get(key)
                PARAMS.append(f"{key}: {desc}" + (f"（可选：{'|'.join(OPTIONS)}）" if OPTIONS else ""))
            LINES.append(f"- {spec.name}({', '.join(PARAMS)}): {spec.description}")
        return "\n".join(LINES)

    def validate_args(self, spec: SkillSpec, args: dict[str, Any]) -> Optional[str]:
        """参数名逐个对照注册表，返回第一条错误描述；None 表示合法。"""
        for key in args:
            if key not in spec.parameters:
                return f"技能 {spec.name} 不接受参数 {key!r}"
        return None


def build_default_registry(vision: BrainActor, stop_event: threading.Event) -> SkillRegistry:
    """把能调的各层方法包成技能。handler 用 lambda 推迟查找，init 时不依赖注册顺序。"""
    REGISTRY = SkillRegistry()
    REGISTRY.register(SkillSpec(
        name="move_arm",
        description="按世界方向小幅移动夹爪，保持当前姿态。方向含上下左右前后。",
        parameters={
            "direction": "方向：up|down|left|right|forward|backward",
            "distance_m": "移动距离，米，默认 0.03。可省略。",
        },
        handler=lambda **kw: move_arm(stop_event=stop_event, **kw),
        requires_wait=False,
    ))
    REGISTRY.register(SkillSpec(
        name="start_ik_simulate",
        description="先确认第一人称画面里有方块，再开始 IK 抓取模拟（悬停→下降→闭合→抬升）。",
        parameters={"gripper_mm": "夹爪闭合开口，毫米。可省略。", "record": "是否录制，布尔。可省略。"},
        handler=lambda **kw: start_ik_simulate(stop_event=stop_event, **kw),
        requires_wait=False,
    ))
    REGISTRY.register(SkillSpec(
        name="start_act_grasp",
        description="先确认第一人称画面里有方块，再用训练好的 ACT 策略逐帧推理完成抓取（不走 IK 流水线）。",
        parameters={
            "model": "ACT 模型名，从配置的模型枚举里选。可省略，默认用配置里的默认模型。",
            "record": "是否录制，布尔。可省略。",
        },
        handler=lambda **kw: start_act_grasp(stop_event=stop_event, **kw),
        requires_wait=False,
        choices={"model": list(POLICY_MODELS)},
    ))
    REGISTRY.register(SkillSpec(
        name="scan_for_cube",
        description="腕部相机逐格扫描工作空间，用几何投影判断方块是否进入视野。返回是否找到以及找到时的关节构型。",
        parameters={},
        handler=lambda **kw: scan_for_cube(vision, stop_event),
        requires_wait=False,
    ))
    return REGISTRY
