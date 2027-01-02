"""BrainController：大脑层。

状态机驱动的任务规划器：读场景状态 → 问 LLM 选下一个技能 → 执行 → 看结果 → 循环。
LLM 只能从注册表里的技能选，参数按注册表校验；LLM 的任何输出都不可信。

状态机：
    IDLE ──start_task──► RUNNING ──ok──► SUCCESS ──reset──► IDLE
      ▲                   │
      │                   ├──失败且未超限──► FAILED_RETRY ──retry──► RUNNING
      └──reset────────────┘                      │
                                    超限/stop──► STOPPED ──reset──► IDLE
"""

from __future__ import annotations

import json
import re
import threading
from enum import Enum, auto
from typing import Any, Optional

from function.LogicSystem import BaseService, LogicSystem
from function.TaskHandle import TaskHandle
from function.TaskSystem import TaskSystem
from brain_controller.brain.brainActor import BrainActor
from brain_controller.tool.skill import SkillRegistry, build_default_registry


class BrainState(Enum):
    """大脑的状态。STOPPED 是终态，进入后不再转移。"""

    IDLE = auto()
    RUNNING = auto()
    FAILED_RETRY = auto()
    SUCCESS = auto()
    STOPPED = auto()


# 转移表：当前状态 → 允许进入的状态集合。所有状态变更必须经 _transition 查这张表。
TRANSITIONS: dict[BrainState, set[BrainState]] = {
    BrainState.IDLE: {BrainState.RUNNING, BrainState.STOPPED},
    BrainState.RUNNING: {BrainState.SUCCESS, BrainState.FAILED_RETRY, BrainState.STOPPED},
    BrainState.FAILED_RETRY: {BrainState.RUNNING, BrainState.STOPPED},
    BrainState.SUCCESS: {BrainState.IDLE, BrainState.STOPPED},
    BrainState.STOPPED: {BrainState.IDLE},
}


SYSTEM_PROMPT: str = (
    "你是一个机械臂任务规划器。根据当前场景状态，从可用技能中选择下一个要执行的技能。"
    "只输出一个 JSON 对象，不要输出任何其他文字。"
)
REPLY_FORMAT: str = '回复格式：{"skill": "<技能名>", "args": {<参数>}, "reason": "<一句话理由>"}'


class BrainController(BaseService):
    """大脑层入口：状态机 + 技能注册表 + 后台规划循环。"""

    MAX_RETRY: int = 3
    TASK_NAME: str = "brain-run"
    SKILL_WAIT_TIMEOUT_S: float = 60.0  # 等技能后台任务结束的上限
    # 从 LLM 回复里抠出第一个 JSON 对象，容忍 ```json 围栏和前后废话
    JSON_PATTERN: re.Pattern[str] = re.compile(r"\{.*\}", re.DOTALL)

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._actor: BrainActor = BrainActor()
        self._registry: SkillRegistry = SkillRegistry()
        self._state: BrainState = BrainState.IDLE
        self._lock: threading.RLock = threading.RLock()
        self._retry_count: int = 0
        self._goal: str = ""
        self._last_error: str = ""
        self._history: list[dict[str, Any]] = []
        # 版本号：每次 start/reset 时 +1。LLM 回来时版本对不上就丢弃，防止"回复回来时世界已经变了"
        self._version: int = 0
        self._stop_event: threading.Event = threading.Event()

    def init(self, *args: Any, **kwargs: Any) -> None:
        self._actor.init()
        self._registry = build_default_registry(self._actor, self._stop_event)

    def unload(self) -> None:
        self.stop()

    # ---------- Get ----------
    @property
    def state(self) -> BrainState:
        with self._lock:
            return self._state

    @property
    def state_name(self) -> str:
        return self.state.name

    @property
    def goal(self) -> str:
        with self._lock:
            return self._goal

    @property
    def last_error(self) -> str:
        with self._lock:
            return self._last_error

    @property
    def history(self) -> list[dict[str, Any]]:
        with self._lock:
            return list(self._history)

    @property
    def skills(self) -> list[str]:
        return list(self._registry._skills.keys())

    @property
    def llm_ready(self) -> bool:
        """LLM 配置是否齐全（给网页提示用）。"""
        return self._actor.ready

    @property
    def use_images(self) -> bool:
        """当前是否允许向 LLM 附带图片。"""
        return self._actor.use_images

    # ---------- 其他 ----------
    def start_task(self, goal: str, use_images: bool = True) -> dict[str, Any]:
        """给大脑一个目标，开始规划。只能从 IDLE 启动，非法状态转移直接抛异常。"""
        self._actor.set_use_images(use_images)
        with self._lock:
            self._transition(BrainState.RUNNING)
            self._goal = goal
            self._retry_count = 0
            self._last_error = ""
            self._history.clear()
            self._version += 1
            self._stop_event.clear()
            VERSION = self._version

        HANDLE = TaskHandle(self.TASK_NAME, lambda: self._run_loop(VERSION), self._stop_event)
        TaskSystem.getInstance().submit(HANDLE)
        return {"ok": True, "state": self.state_name, "goal": goal}

    def stop(self) -> dict[str, Any]:
        """请求停止。幂等安全操作：已在 STOPPED 时只做取消，不再重复转移。"""
        with self._lock:
            self._version += 1
            self._stop_event.set()
            self._cancel_current_skill()
            if self._state is not BrainState.STOPPED:
                self._transition(BrainState.STOPPED)
        self._join_brain_task()
        return {"ok": True, "state": self.state_name}

    def reset(self) -> dict[str, Any]:
        """回到 IDLE。SUCCESS / STOPPED 可进；运行中调用直接抛异常。"""
        with self._lock:
            self._transition(BrainState.IDLE)
            self._goal = ""
            self._retry_count = 0
            self._last_error = ""
            self._history.clear()
        return {"ok": True, "state": self.state_name}

    def skill_specs(self) -> list[dict[str, Any]]:
        """给网页手动画技能列表用：名字、描述、参数说明、可选枚举值。"""
        return [
            {
                "name": spec.name,
                "description": spec.description,
                "parameters": dict(spec.parameters),
                "choices": dict(spec.choices),
            }
            for spec in self._registry._skills.values()
        ]

    def run_skill(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        """网页手动执行一次技能。只允许 IDLE，参数照注册表校验，同步返回结果。"""
        if self.state is not BrainState.IDLE:
            return {"ok": False, "reason": f"当前状态 {self.state_name}，只有 IDLE 能手动执行技能"}
        SPEC = self._registry.get(name)
        if SPEC is None:
            return {"ok": False, "reason": f"技能 {name!r} 不在白名单"}
        ERROR = self._registry.validate_args(SPEC, args)
        if ERROR is not None:
            return {"ok": False, "reason": ERROR}

        self._stop_event.clear()  # 上一次 stop 留下的取消标志不能影响手动执行
        try:
            return SPEC.handler(**args)
        except Exception as EXC:
            return {"ok": False, "reason": repr(EXC)}

    # ---------- 内部：状态机 ----------
    def _transition(self, target: BrainState) -> None:
        """唯一的状态写入口。非法转移属于规则错误，直接抛异常中断；内部自己加锁。"""
        with self._lock:
            if target not in TRANSITIONS[self._state]:
                raise RuntimeError(f"非法状态转移 {self._state.name} -> {target.name}")
            print(f"[Brain] {self._state.name} -> {target.name}")
            self._state = target

    def _is_stale(self, version: int) -> bool:
        """发问时的版本和当前不一致，说明期间 stop/reset 过，这次回复作废。"""
        return version != self._version

    # ---------- 内部：规划循环 ----------
    def _run_loop(self, version: int) -> None:
        """后台主体：问 LLM → 校验 → 调技能 → 看结果 → 转移。直到成功/超限/被停止。"""
        try:
            while not self._stop_event.is_set():
                # 失败后的重试：FAILED_RETRY -> RUNNING，统一在循环顶部处理
                with self._lock:
                    if self._state is BrainState.FAILED_RETRY:
                        self._transition(BrainState.RUNNING)

                REPLY = self._ask_llm()
                if REPLY is None:
                    if self._on_skill_failure("LLM 无响应", version):
                        continue
                    return
                if self._is_stale(version):
                    return

                SKILL, ARGS, ERROR = self._parse_reply(REPLY)
                if ERROR is not None:
                    if self._on_skill_failure(ERROR, version):
                        continue
                    return
                if self._is_stale(version):
                    return

                print(f"[Brain] LLM 选择技能: {SKILL} {ARGS}")
                RESULT = self._execute_skill(SKILL, ARGS)
                if RESULT is None:
                    return  # 已被停止
                if self._is_stale(version):
                    return

                if RESULT["ok"]:
                    with self._lock:
                        self._history.append({"skill": SKILL, "args": ARGS, "ok": True})
                    self._transition(BrainState.SUCCESS)
                    return
                else:
                    with self._lock:
                        self._retry_count += 1
                        self._last_error = RESULT["reason"]
                        self._history.append({"skill": SKILL, "args": ARGS, "ok": False, "reason": RESULT["reason"]})
                        if self._retry_count >= self.MAX_RETRY:
                            self._transition(BrainState.STOPPED)
                            return
                        self._transition(BrainState.FAILED_RETRY)
                    continue
        except Exception as EXC:
            print(f"[Brain] 规划循环异常: {EXC!r}")
            with self._lock:
                self._cancel_current_skill()# 卡死/异常时不能留技能线程继续动机械臂
                self._last_error = repr(EXC)
                # stop() 可能已把状态推进 STOPPED，这里再转一次会二次抛错
                if self._state is not BrainState.STOPPED:
                    self._transition(BrainState.STOPPED)

    def _ask_llm(self) -> Optional[str]:
        """组 prompt 并调 LLM。返回原始文本，失败 None。"""
        with self._lock:
            PROMPT = self._build_prompt()
        return self._actor.request(SYSTEM_PROMPT, PROMPT)

    def _build_prompt(self) -> str:
        """调用方持锁。把目标、历史、场景状态、技能清单、回复格式拼成一个 user prompt。"""
        SCENE = self._scene_summary()
        HISTORY_LINES = [
            f"- {item['skill']}({item.get('args', {})}) -> {'成功' if item['ok'] else '失败: ' + item.get('reason', '')}"
            for item in self._history
        ]
        PARTS: list[str] = [
            f"目标：{self._goal}",
            f"已尝试：{len(self._history)} 次",
            *HISTORY_LINES,
            f"当前场景：{json.dumps(SCENE, ensure_ascii=False)}",
            "可用技能：",
            self._registry.describe_for_prompt(),
            REPLY_FORMAT,
        ]
        return "\n".join(PARTS)

    def _scene_summary(self) -> dict[str, Any]:
        """调用方持锁。把仿真状态压成几个 LLM 能读的数字。"""
        from simulate.arm_simulate.arm_manager import ArmSimulateManager
        from simulate.cube_simulate.cube_simulate_manager import CubeSimulateManager

        CUBE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_state()
        ARM = LogicSystem.getInstance().get(ArmSimulateManager)
        return {
            "cube_pos": [round(v, 3) for v in CUBE["pos"]],
            "cube_yaw_deg": CUBE["yaw_deg"],
            "arm_busy": ARM.actor.motion_busy,
        }

    def _parse_reply(self, text: str) -> tuple[Optional[str], dict[str, Any], Optional[str]]:
        """解析 LLM 回复，三道检查：能抠出 JSON / skill 在白名单 / 参数合法。
        返回 (skill, args, error)，error 非 None 时前两项无效。"""
        MATCH = self.JSON_PATTERN.search(text)
        if MATCH is None:
            return None, {}, "回复中没有 JSON 对象"
        try:
            REPLY = json.loads(MATCH.group(0))
        except json.JSONDecodeError as EXC:
            return None, {}, f"JSON 解析失败: {EXC}"
        if not isinstance(REPLY, dict):
            return None, {}, "回复不是 JSON 对象"

        SKILL_NAME = REPLY.get("skill")
        ARGS = REPLY.get("args") or {}
        if not isinstance(SKILL_NAME, str) or not isinstance(ARGS, dict):
            return None, {}, "skill 必须是字符串，args 必须是对象"

        SPEC = self._registry.get(SKILL_NAME)
        if SPEC is None:
            return None, {}, f"技能 {SKILL_NAME!r} 不在白名单"
        ERROR = self._registry.validate_args(SPEC, ARGS)##验证参数是否合法
        if ERROR is not None:
            return None, {}, ERROR
        return SKILL_NAME, ARGS, None

    def _execute_skill(self, skill: str, args: dict[str, Any]) -> Optional[dict[str, Any]]:
        """调技能，等它的后台任务结束，把结果翻译成 ok/reason。
        被停止时返回 None。"""
        SPEC = self._registry.get(skill)
        assert SPEC is not None  # _parse_reply 已校验过白名单

        from simulate.arm_simulate.arm_manager import ArmSimulateManager

        ARM = LogicSystem.getInstance().get(ArmSimulateManager)
        if SPEC.requires_idle_arm and ARM.actor.motion_busy:
            return {"ok": False, "reason": "机械臂忙"}

        CALL_RESULT = SPEC.handler(**args)
        # 同步技能（如 query_state）：返回值即结果，没有后台任务
        if not SPEC.requires_wait:
            return {"ok": bool(CALL_RESULT.get("ok", True)),
                    "reason": CALL_RESULT.get("reason", "")}

        # 异步技能（如 grasp_cube）：handler 返回的 dict 是活字典，任务结束后才定稿；
        # task.ok 只反映线程有没有抛异常，业务成败在 dict 里。两者都看。
        HANDLE = self._wait_for_skill_done(skill)
        if HANDLE is None:
            return None  # 等待中大脑被停止
        if not HANDLE.ok:
            return {"ok": False, "reason": HANDLE.error or "技能线程异常"}
        if not CALL_RESULT.get("ok", True):
            return {"ok": False, "reason": CALL_RESULT.get("reason", "技能执行失败")}
        return {"ok": True}

    def _wait_for_skill_done(self, skill: str) -> Optional[TaskHandle]:
        """按名字找到技能启动的后台任务，等到它结束。

        返回句柄（可能 ok 可能不 ok）；等待中被停止返回 None。
        超时仍未结束说明技能卡死，抛 TimeoutError 中断，绝不当成失败或成功。
        """
        TASK_NAME = self._skill_task_name(skill)
        HANDLE: Optional[TaskHandle] = None
        WAITED_S: float = 0.0
        while HANDLE is None and WAITED_S < self.SKILL_WAIT_TIMEOUT_S:#再次启动同一个项目的时候，等待任务登记，超时返回 None
            if self._stop_event.wait(0.05):
                return None
            WAITED_S += 0.05
            try:
                HANDLE = TaskSystem.getInstance().get_task_by_name(TASK_NAME)
            except KeyError:
                continue
            if not HANDLE.started:
                HANDLE = None  # 同名旧任务已结束且未启动，继续等新的

        if HANDLE is None:
            raise TimeoutError(f"技能 {skill} 在 {self.SKILL_WAIT_TIMEOUT_S}s 内没登记任务 {TASK_NAME}")
        if not HANDLE.wait_done(timeout_s=self.SKILL_WAIT_TIMEOUT_S):
            raise TimeoutError(f"技能 {skill} 超过 {self.SKILL_WAIT_TIMEOUT_S}s 仍未结束")
        return HANDLE

    def _skill_task_name(self, skill: str) -> str:
        """技能名 → 它在 TaskSystem 里登记的任务名。"""
        return f"{skill}-run"

    def _cancel_current_skill(self) -> None:
        """stop 时调用：把技能启动的后台任务取消掉。调用方持锁。"""
        for skill in self._registry._skills:
            TaskSystem.getInstance().stop_task(self._skill_task_name(skill), timeout_s=0)

    def _on_skill_failure(self, reason: str, version: int) -> bool:
        """LLM 没答出来 / 回复不合法：计入重试，超限进 STOPPED。
        返回 True=还有机会（已进 FAILED_RETRY），False=已终态或回复已过期。"""
        with self._lock:
            if self._is_stale(version):
                return False
            self._retry_count += 1
            self._last_error = reason
            self._history.append({"skill": None, "ok": False, "reason": reason})
            if self._retry_count >= self.MAX_RETRY:
                self._transition(BrainState.STOPPED)
                return False
            self._transition(BrainState.FAILED_RETRY)
            return True

    def _join_brain_task(self) -> None:
        try:
            HANDLE = TaskSystem.getInstance().get_task_by_name(self.TASK_NAME)
        except KeyError:
            return
        HANDLE.join(timeout_s=2.0)