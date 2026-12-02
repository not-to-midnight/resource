"""GraspSimulateManager：夹取业务入口。

职责：按 cube 当前位姿生成 tcp 抓取位姿，驱动机械臂走完
hover → descend → close → lift 四段流水线，并对外提供单次抓取与循环抓取接口。
IK、轨迹插值仍由 ArmSimulateManager 执行；方块位姿来自 CubeSimulateManager，
采样记录交给 MonitorSimulateManager。夹取参数与位姿状态都在 GraspActor 里。
"""

import math
import os
import sys
import threading
from typing import Any, Optional

import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from function.LogicSystem import BaseService, LogicSystem
from function.TaskHandle import TaskHandle
from function.TaskSystem import TaskSystem

from simulate.arm_simulate.arm_manager import ArmSimulateManager
from simulate.config import IK_INITIAL_GRIPPER_MM
from simulate.cube_simulate.cube_simulate_manager import CubeSimulateManager
from simulate.grasp_simulate.grasp_actor import GraspActor
from simulate.monitor_simulate.monitor_simulate_manager import MonitorSimulateManager

GRASP_STAGES: tuple[str, ...] = ("hover", "descend", "close", "lift")


class GraspSimulateManager(BaseService):
    """抓取流水线与循环抓取调度（由 LogicSystem 驱动生命周期）。"""

    # ---------- 生命周期 ----------
    def __init__(self, actor: Optional[GraspActor] = None) -> None:
        self._actor: GraspActor = actor if actor is not None else GraspActor()
        self._running: bool = False

    def init(self) -> None:
        self.start()

    def unload(self) -> None:
        self.stop()

    def start(self) -> None:
        if self._running:
            return
        self._running = True

    def stop(self) -> None:
        self._running = False
        TASK_SYSTEM = TaskSystem.getInstance()
        TASKS: list[TaskHandle] = []
        for NAME in ("grasp-run", "grasp-loop"):
            try:
                TASKS.append(TASK_SYSTEM.get_task_by_name(NAME))
            except KeyError:
                pass
        for TASK in TASKS:
            TASK_ID = TASK.task_id
            if TASK_ID is not None:
                TASK_SYSTEM.cancel(TASK_ID)
        for TASK in TASKS:
            TASK.join(timeout_s=1.0)

    # ---------- Set ----------
    def set_actor(self, actor: GraspActor) -> None:
        self._actor = actor

    # ---------- Get ----------
    @property
    def actor(self) -> GraspActor:
        return self._actor

    @property
    def arm(self) -> ArmSimulateManager:
        """机械臂业务管理器：IK 与轨迹的真正执行者。"""
        return LogicSystem.getInstance().get(ArmSimulateManager)

    # ---------- 其他 ----------
    def move_to_cube(self, gripper_mm: Optional[float] = None, record: bool = False) -> dict[str, Any]:
        """按 cube 当前位姿生成抓取位姿，并在后台线程执行四段流水线。"""
        ACTOR = self.actor
        CUBE_STATE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_state()
        POS = CUBE_STATE["pos"]  # cube 中心
        YAW = math.radians(CUBE_STATE["yaw_deg"])
        # 工具轴朝下 + 绕世界 Z 旋转 cube 的 yaw，让两指与 cube 侧面平行
        GRASP_ROT = np.array(
            [
                [math.cos(YAW), -math.sin(YAW), 0.0],
                [math.sin(YAW), math.cos(YAW), 0.0],
                [0.0, 0.0, 1.0],
            ]
        ) @ np.diag([1.0, -1.0, -1.0])
        GRASP_POS = [POS[0], POS[1], POS[2] - ACTOR.tcp_below_m]
        ACTOR.set_grasp_pose(GRASP_POS, GRASP_ROT)
        ACTOR.set_close_mm(gripper_mm if gripper_mm is not None else IK_INITIAL_GRIPPER_MM)

        RESULT: dict[str, Any] = {"ok": True, "stages": list(GRASP_STAGES)}
        # 先验证抓取位姿可达，避免线程启动后才发现不可达（悬停位姿由它向上连续解出）
        if not self.arm.solve_to_pose(self.arm.actor, GRASP_POS, GRASP_ROT, gripper_mm=None).get("ok"):
            RESULT.update(ok=False, stage="descend", reason=f"抓取位姿不可达：{GRASP_POS}")
            return RESULT

        STOP_EVENT = threading.Event()

        def run() -> None:
            self._grasp_run(STOP_EVENT, record, RESULT)

        HANDLE = TaskHandle("grasp-run", run, STOP_EVENT)
        TaskSystem.getInstance().submit(HANDLE)
        return RESULT

    def _grasp_run(
        self,
        stop_event: threading.Event,
        record: bool,
        result: dict[str, Any],
    ) -> None:
        """四段抓取流水线的后台实现；共用一次 begin/end_motion。"""
        ARM = self.arm
        ARM_ACTOR = ARM.actor
        if not ARM_ACTOR.begin_motion():
            result.update(ok=False, reason="已有运动在执行")
            return

        GRASP_POS = self.actor.grasp_pos
        GRASP_ROT = self.actor.grasp_rot
        HOVER_POS = self.actor.get_hover_pos()
        LIFT_POS = self.actor.get_lift_pos()

        MONITOR: Optional[MonitorSimulateManager] = None
        RECORD_ID: Optional[str] = None
        if record:
            MONITOR = LogicSystem.getInstance().get(MonitorSimulateManager)
            CUBE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_by_id(0)
            RECORD_ID = MONITOR.start_recording(
                {"kind": "grasp", "stages": list(result.get("stages", []))},
                ARM_ACTOR,
                CUBE,
            )

        try:
            # 先解抓取位姿（多起点保证可达），再由它向上连续解出悬停位姿：
            # 两段处在同一构型分支上，下降才不会中途翻肘横向扫过去撞跑方块
            SOLVE_GRASP = ARM.solve_to_pose(ARM_ACTOR, GRASP_POS, GRASP_ROT, gripper_mm=None)
            if not SOLVE_GRASP.get("ok"):
                result.update(ok=False, stage="descend", reason=SOLVE_GRASP.get("reason", "IK 失败"))
                return
            Q_GRASP = SOLVE_GRASP["_q_goal"].copy()
            SOLVE_HOVER = ARM.solve_along_line(ARM_ACTOR, Q_GRASP, GRASP_POS, HOVER_POS, GRASP_ROT)
            if not SOLVE_HOVER.get("ok"):
                result.update(ok=False, stage="hover", reason=SOLVE_HOVER.get("reason", "IK 失败"))
                return
            Q_HOVER = SOLVE_HOVER["_q_goal"].copy()

            # -------- stage 1: hover（张开夹爪移动到 cube 正上方） --------
            ARM_ACTOR.set_gripper_mm(self.actor.approach_open_mm)
            Q_NOW = np.array(ARM_ACTOR.get_arm_qpos(), dtype=float)
            DUR = ARM.start_trajectory(ARM_ACTOR, Q_NOW, Q_HOVER, release_on_finish=False)
            if stop_event.wait(DUR + 0.2):
                return

            # -------- stage 2: descend（垂直下降到抓取位姿） --------
            Q_NOW = np.array(ARM_ACTOR.get_arm_qpos(), dtype=float)
            DUR = ARM.start_trajectory(ARM_ACTOR, Q_NOW, Q_GRASP, release_on_finish=False)
            if stop_event.wait(DUR + 0.2):
                return

            # -------- stage 3: close（两指夹紧，靠摩擦真实抓取） --------
            ARM_ACTOR.set_gripper_mm(self.actor.close_mm)
            if stop_event.wait(0.4):
                return

            # -------- stage 4: lift（抬升；IK 失败则复用已验证可达的 hover 解） --------
            SOLVE_LIFT = ARM.solve_along_line(ARM_ACTOR, Q_GRASP, GRASP_POS, LIFT_POS, GRASP_ROT)
            Q_LIFT = SOLVE_LIFT["_q_goal"].copy() if SOLVE_LIFT.get("ok") else Q_HOVER
            Q_NOW = np.array(ARM_ACTOR.get_arm_qpos(), dtype=float)
            DUR = ARM.start_trajectory(ARM_ACTOR, Q_NOW, Q_LIFT, release_on_finish=False)
            if stop_event.wait(DUR + 0.2):
                return

            result["ok"] = True
            result["final_pos"] = LIFT_POS
        except Exception as e:
            result.update(ok=False, reason=str(e))
        finally:
            ARM.cancel_trajectory()
            if MONITOR is not None:
                MONITOR.stop_recording(
                    RECORD_ID,
                    "completed" if result.get("ok") else "failed",
                    {"ok": result.get("ok"), "reason": result.get("reason", "")},
                )
            ARM_ACTOR.end_motion()

    def start_loop(self, count: int = 10, record: bool = False) -> dict[str, Any]:
        """循环 N 次：随机 cube → 抓取；record=True 时每轮都落一条 monitor 记录。"""
        try:
            LOOP_TASK = TaskSystem.getInstance().get_task_by_name("grasp-loop")
        except KeyError:
            pass
        else:
            if not LOOP_TASK.done:
                return {"ok": False, "reason": "循环已在执行"}

        STOP_EVENT = threading.Event()

        def run() -> None:
            self._loop_run(STOP_EVENT, count, record)

        HANDLE = TaskHandle("grasp-loop", run, STOP_EVENT)
        TaskSystem.getInstance().submit(HANDLE)
        return {"ok": True, "count": count, "recording": record}

    def stop_loop(self) -> dict[str, Any]:
        TASK_SYSTEM = TaskSystem.getInstance()
        try:
            LOOP_TASK = TASK_SYSTEM.get_task_by_name("grasp-loop")
        except KeyError:
            pass
        else:
            TASK_ID = LOOP_TASK.task_id
            if TASK_ID is not None:
                TASK_SYSTEM.cancel(TASK_ID)
        return {"ok": True, "loop": False}

    def _loop_run(
        self,
        stop_event: threading.Event,
        count: int,
        record: bool,
    ) -> None:
        """循环体：randomize_cube → move_to_cube。"""
        ARM_ACTOR = self.arm.actor
        for _ in range(count):
            if stop_event.is_set():
                return
            LogicSystem.getInstance().get(CubeSimulateManager).randomize_cube()
            self.move_to_cube(record=record)
            wait_start = 5.0
            while not ARM_ACTOR.motion_busy and wait_start > 0:
                if stop_event.wait(0.05):
                    return
                wait_start -= 0.05
            timeout = 60.0
            while ARM_ACTOR.motion_busy and timeout > 0:
                if stop_event.wait(0.2):
                    return
                timeout -= 0.2
