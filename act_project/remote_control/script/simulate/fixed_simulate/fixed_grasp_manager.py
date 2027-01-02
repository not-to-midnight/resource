"""固定位抓取采集：不扫描，方块只在固定点附近，机械臂每集从同一悬停位起手。

与 grasp_simulate_manager 的扫描方案完全独立：只依赖 Arm / Cube / Monitor 三个底层 Manager，
每集流程固定为「随机方块 → 解悬停(15cm) → 移到悬停 → 开录 → 下降 → 夹紧 → 抬升 → 验收」。
"""

import math
import os
import random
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
from simulate.config import (
    AUTO_COLLECT_COUNT,
    AUTO_COLLECT_FIXED,
    CUBE_INITIAL_SIZE_MM,
    FIXED_BASE_XY,
    FIXED_CUBE_JITTER_M,
    FIXED_CUBE_YAW_DEG,
    FIXED_HOVER_M,
    IK_APPROACH_OPEN_MM,
    IK_GRASP_LIFT_M,
    IK_GRASP_TCP_BELOW_M,
    IK_INITIAL_GRIPPER_MM,
)
from simulate.cube_simulate.cube_simulate_manager import CubeSimulateManager
from simulate.monitor_simulate.monitor_simulate_manager import MonitorSimulateManager

#region 常量
LOOP_TASK_NAME: str = "fixed-loop"  # 采集循环
GRASP_TASK_NAME: str = "fixed-grasp-run"  # 单次抓取
RECORD_KIND: str = "fixed"  # 记录类型
GRASP_MIN_LIFT_M: float = 0.04  # 方块相对抓取前至少抬高 4cm
GRASP_MAX_TCP_M: float = 0.05  # 方块中心与 TCP 最大允许距离
VERIFY_SETTLE_S: float = 0.3  # 复查前等待，排除瞬时弹起
MOVE_SETTLE_S: float = 0.25  # 轨迹结束后多等一会儿，让相机位姿更新到位
#endregion


class FixedGraspSimulateManager(BaseService):
    """固定位抓取：随机小范围方块 + 固定悬停起手，循环采集并录制。"""

    #region 生命周期
    def __init__(self) -> None:
        self._running: bool = False
        self._fixed_q: Optional[np.ndarray] = None  # 固定起手构型，首次使用时解一次并缓存

    def init(self) -> None:
        self.start()
        if AUTO_COLLECT_FIXED:  # 固定位采集实例启动即自动循环，无需网页点击
            print(f"[FixedGrasp] 固定位自动采集已启动，循环上限 {AUTO_COLLECT_COUNT} 次")
            self.start_loop(AUTO_COLLECT_COUNT, record=True)

    def unload(self) -> None:
        self.stop()

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False
        TASKS = TaskSystem.getInstance()
        for NAME in (LOOP_TASK_NAME, GRASP_TASK_NAME):
            TASKS.stop_task(NAME, timeout_s=1.0)
    #endregion

    #region 查询
    @property
    def arm(self) -> ArmSimulateManager:
        return LogicSystem.getInstance().get(ArmSimulateManager)

    @property
    def cube(self) -> CubeSimulateManager:
        return LogicSystem.getInstance().get(CubeSimulateManager)

    def get_state(self) -> dict[str, Any]:
        """固定位方案的当前状态：方块位姿 + 机械臂关节角 + 固定起手构型。"""
        CUBE_STATE = self.cube.get_cube_state()
        Q = [round(math.degrees(v), 1) for v in self.arm.actor.get_arm_qpos()]
        try:
            FIXED = [round(math.degrees(v), 1) for v in self.fixed_joints()]
        except RuntimeError:
            FIXED = []
        return {
            "ok": True,
            "cube": CUBE_STATE,
            "angles_deg": Q,
            "fixed_angles_deg": FIXED,
            "hover_m": FIXED_HOVER_M,
            "base_xy": FIXED_BASE_XY,
            "jitter_m": FIXED_CUBE_JITTER_M,
            "yaw_deg": FIXED_CUBE_YAW_DEG,
        }
    #endregion

    #region 固定机位
    def randomize_cube(self) -> dict[str, Any]:
        """把方块放到固定点附近：±FIXED_CUBE_JITTER_M 的地面随机位置 + ±FIXED_CUBE_YAW_DEG 的 yaw。"""
        HALF = CUBE_INITIAL_SIZE_MM / 2000.0
        POS = [
            FIXED_BASE_XY[0] + random.uniform(-FIXED_CUBE_JITTER_M, FIXED_CUBE_JITTER_M),
            FIXED_BASE_XY[1] + random.uniform(-FIXED_CUBE_JITTER_M, FIXED_CUBE_JITTER_M),
            HALF,
        ]
        CUBE = self.cube.get_cube_by_id(0)
        CUBE.set_pose(POS)
        CUBE.set_rotation(_yaw_quaternion(math.radians(random.uniform(-FIXED_CUBE_YAW_DEG, FIXED_CUBE_YAW_DEG))))
        CUBE.commit_pose_to_sim()  # 立即写进 qpos 并 mj_forward，后续读位姿才是新值
        return {"ok": True, **self.cube.get_cube_state()}

    def fixed_hover_pos(self, cube_pos: list[float]) -> list[float]:
        """固定点正上方的悬停位（用于展示）；真实起手构型见 fixed_joints()。"""
        return [FIXED_BASE_XY[0], FIXED_BASE_XY[1], cube_pos[2] + FIXED_HOVER_M]

    def fixed_joints(self) -> np.ndarray:
        """固定起手构型：在固定中心点、yaw=0 处解一次悬停位并缓存。

        每集机械臂都回到同一组关节角（而不是按方块位置重新解 IK），
        这样不同方块只带来画面与下降方向的小差异，起始状态保持一致。
        """
        if self._fixed_q is not None:
            return self._fixed_q
        HALF = CUBE_INITIAL_SIZE_MM / 2000.0
        CENTER = [FIXED_BASE_XY[0], FIXED_BASE_XY[1], HALF - IK_GRASP_TCP_BELOW_M]
        HOVER = [CENTER[0], CENTER[1], CENTER[2] + FIXED_HOVER_M]
        ROT = np.diag([1.0, -1.0, -1.0])  # 工具轴朝下，yaw=0
        SOLVE = self.arm.solve_to_pose(self.arm.actor, HOVER, ROT, gripper_mm=None)
        if not SOLVE.get("ok"):
            raise RuntimeError(f"固定悬停位不可达：{[round(v, 3) for v in HOVER]}")
        self._fixed_q = SOLVE["_q_goal"].copy()
        return self._fixed_q

    def prepare(self, stop_event: Optional[threading.Event] = None) -> dict[str, Any]:
        """网页按钮：随机方块 → 回固定起手构型，之后可直接用 ACT 模型抓取。"""
        STOP = stop_event if stop_event is not None else threading.Event()
        STATE = self.randomize_cube()
        try:
            Q_HOVER = self.fixed_joints()
        except RuntimeError as e:
            return {"ok": False, "reason": str(e), "cube": STATE}
        ARM = self.arm
        ARM_ACTOR = ARM.actor
        if not ARM_ACTOR.begin_motion():
            return {"ok": False, "reason": "已有运动在执行", "cube": STATE}
        try:
            ARM_ACTOR.set_gripper_mm(IK_APPROACH_OPEN_MM)
            Q_NOW = np.array(ARM_ACTOR.get_arm_qpos(), dtype=float)
            DURATION = ARM.start_trajectory(ARM_ACTOR, Q_NOW, Q_HOVER, release_on_finish=False)
            if STOP.wait(DURATION + MOVE_SETTLE_S):
                return {"ok": False, "reason": "已停止", "cube": STATE}
        finally:
            ARM_ACTOR.end_motion()
        return {"ok": True, **self.get_state()}

    def goto_fixed(self, stop_event: Optional[threading.Event] = None) -> dict[str, Any]:
        """只把机械臂移到固定起手构型（不动方块），供「选中固定位模型后直接抓取」使用。"""
        STOP = stop_event if stop_event is not None else threading.Event()
        try:
            Q_HOVER = self.fixed_joints()
        except RuntimeError as e:
            return {"ok": False, "reason": str(e)}
        ARM = self.arm
        ARM_ACTOR = ARM.actor
        if not ARM_ACTOR.begin_motion():
            return {"ok": False, "reason": "已有运动在执行"}
        try:
            ARM_ACTOR.set_gripper_mm(IK_APPROACH_OPEN_MM)
            Q_NOW = np.array(ARM_ACTOR.get_arm_qpos(), dtype=float)
            DURATION = ARM.start_trajectory(ARM_ACTOR, Q_NOW, Q_HOVER, release_on_finish=False)
            if STOP.wait(DURATION + MOVE_SETTLE_S):
                return {"ok": False, "reason": "已停止"}
        finally:
            ARM_ACTOR.end_motion()
        return {"ok": True, **self.get_state()}

    def _solve_grasp(self, cube_pos: list[float], yaw_deg: float) -> dict[str, Any]:
        """解抓取位：以固定起手构型为种子，保证下降过程不换肘，只做小幅位置修正。"""
        ARM = self.arm
        ARM_ACTOR = ARM.actor
        YAW = math.radians(yaw_deg)
        # 工具轴朝下 + 绕世界 Z 对齐方块 yaw，让两指与方块侧面平行
        GRASP_ROT = np.array([
            [math.cos(YAW), -math.sin(YAW), 0.0],
            [math.sin(YAW), math.cos(YAW), 0.0],
            [0.0, 0.0, 1.0],
        ]) @ np.diag([1.0, -1.0, -1.0])
        GRASP_POS = [cube_pos[0], cube_pos[1], cube_pos[2] - IK_GRASP_TCP_BELOW_M]
        LIFT_POS = [GRASP_POS[0], GRASP_POS[1], GRASP_POS[2] + IK_GRASP_LIFT_M]
        SOLVE_GRASP = ARM.solve_to_pose(ARM_ACTOR, GRASP_POS, GRASP_ROT, gripper_mm=None, q_seed=self.fixed_joints())
        if not SOLVE_GRASP.get("ok"):
            return {"ok": False, "reason": f"抓取位姿不可达：{[round(v, 3) for v in GRASP_POS]}"}
        return {
            "ok": True,
            "q_grasp": SOLVE_GRASP["_q_goal"].copy(),
            "grasp_pos": GRASP_POS,
            "grasp_rot": GRASP_ROT,
            "lift_pos": LIFT_POS,
        }
    #endregion

    #region 采集
    def start_loop(self, count: int = 10, record: bool = True) -> dict[str, Any]:
        """循环采集：每轮随机方块 → 从固定悬停位抓取一次（record 时落一条数据集记录）。"""
        if TaskSystem.getInstance().is_running(LOOP_TASK_NAME):
            return {"ok": False, "reason": "循环已在执行"}
        STOP_EVENT = threading.Event()

        def run() -> None:
            self._loop_run(STOP_EVENT, count, record)

        TaskSystem.getInstance().submit(TaskHandle(LOOP_TASK_NAME, run, STOP_EVENT))
        return {"ok": True, "count": count, "recording": record, "hover_m": FIXED_HOVER_M}

    def stop_loop(self) -> dict[str, Any]:
        TaskSystem.getInstance().stop_task(LOOP_TASK_NAME, timeout_s=0)
        return {"ok": True, "loop": False}

    def collect_once(self, record: bool = True) -> dict[str, Any]:
        """单次采集：供网页按钮触发；内部同步执行，返回验收结果。"""
        STOP = threading.Event()
        RESULT: dict[str, Any] = {"ok": True}
        STATE = self.randomize_cube()
        SOLUTION = self._solve_grasp(STATE["pos"], STATE["yaw_deg"])
        if not SOLUTION["ok"]:
            return {"ok": False, "reason": SOLUTION["reason"]}
        self._grasp_task(STOP, RESULT, SOLUTION, record)
        return RESULT

    def _loop_run(self, stop_event: threading.Event, count: int, record: bool) -> None:
        """采集循环体：失败样本保留在数据集里但标记 grasp_success=False，训练时按需过滤。"""
        for _ in range(count):
            if stop_event.is_set():
                return
            STATE = self.randomize_cube()
            SOLUTION = self._solve_grasp(STATE["pos"], STATE["yaw_deg"])
            if not SOLUTION["ok"]:
                print(f"[FixedGrasp] 跳过不可达样本: {SOLUTION['reason']}")
                continue
            RESULT: dict[str, Any] = {"ok": True}
            self._grasp_task(stop_event, RESULT, SOLUTION, record)
            if stop_event.is_set():
                return

    def _grasp_task(
        self,
        stop_event: threading.Event,
        result: dict[str, Any],
        solution: dict[str, Any],
        record: bool,
    ) -> None:
        """单次抓取线程体：回固定起手构型 → 开录 → 下降 → 夹紧 → 抬升 → 验收。"""
        ARM = self.arm
        ARM_ACTOR = ARM.actor
        CUBE = self.cube.get_cube_by_id(0)
        INITIAL_CUBE_POS, _ = CUBE.get_cube_pose()
        if not ARM_ACTOR.begin_motion():
            result.update(ok=False, reason="已有运动在执行")
            return

        MONITOR: Optional[MonitorSimulateManager] = None
        RECORD_ID: Optional[str] = None
        try:
            ARM_ACTOR.set_gripper_mm(IK_APPROACH_OPEN_MM)
            Q_NOW = np.array(ARM_ACTOR.get_arm_qpos(), dtype=float)
            DURATION = ARM.start_trajectory(ARM_ACTOR, Q_NOW, self.fixed_joints(), release_on_finish=False)
            if stop_event.wait(DURATION + MOVE_SETTLE_S):
                result.update(ok=False, reason="已停止")
                return
            # 录制起点固定在同一个起手构型，每集方块相对相机的位姿差异只来自 ±3cm / ±15°
            if record:
                MONITOR, RECORD_ID = self._start_record()

            Q_NOW = np.array(ARM_ACTOR.get_arm_qpos(), dtype=float)
            DURATION = ARM.start_trajectory(ARM_ACTOR, Q_NOW, solution["q_grasp"], release_on_finish=False)
            if stop_event.wait(DURATION + 0.2):
                result.update(ok=False, reason="已停止")
                return

            ARM_ACTOR.set_gripper_mm(IK_INITIAL_GRIPPER_MM)
            if stop_event.wait(0.4):
                result.update(ok=False, reason="已停止")
                return

            SOLVE_LIFT = ARM.solve_along_line(
                ARM_ACTOR,
                solution["q_grasp"],
                solution["grasp_pos"],
                solution["lift_pos"],
                solution["grasp_rot"],
            )
            Q_LIFT = SOLVE_LIFT["_q_goal"].copy() if SOLVE_LIFT.get("ok") else self.fixed_joints()
            Q_NOW = np.array(ARM_ACTOR.get_arm_qpos(), dtype=float)
            DURATION = ARM.start_trajectory(ARM_ACTOR, Q_NOW, Q_LIFT, release_on_finish=False)
            if stop_event.wait(DURATION + 0.2):
                result.update(ok=False, reason="已停止")
                return
            if stop_event.wait(VERIFY_SETTLE_S):
                result.update(ok=False, reason="已停止")
                return

            result.update(self._measure_grasp(INITIAL_CUBE_POS))
        except Exception as e:
            result.update(ok=False, reason=str(e))
        finally:
            ARM.cancel_trajectory()
            self._finish_record(MONITOR, RECORD_ID, result)
            ARM_ACTOR.end_motion()
    #endregion

    #region 共用步骤
    def _start_record(self) -> tuple[MonitorSimulateManager, str]:
        MONITOR = LogicSystem.getInstance().get(MonitorSimulateManager)
        CUBE = self.cube.get_cube_by_id(0)
        RECORD_ID = MONITOR.start_recording(
            {"kind": RECORD_KIND, "stages": ["hover", "descend", "close", "lift"], "hover_m": FIXED_HOVER_M},
            self.arm.actor,
            CUBE,
        )
        return MONITOR, RECORD_ID

    def _finish_record(
        self,
        monitor: Optional[MonitorSimulateManager],
        record_id: Optional[str],
        result: dict[str, Any],
    ) -> None:
        if monitor is None:
            return
        monitor.stop_recording(
            record_id,
            "completed" if result.get("ok") else "failed",
            {
                "ok": result.get("ok"),
                "grasp_success": result.get("grasp_success", False),
                "cube_lift_m": result.get("cube_lift_m", 0.0),
                "tcp_distance_m": result.get("tcp_distance_m"),
                "reason": result.get("reason", ""),
            },
        )

    def _measure_grasp(self, initial_cube_pos: list[float]) -> dict[str, Any]:
        """按抬升高度与 TCP 距离判定是否成功：抬高 ≥4cm 且 TCP 距方块中心 ≤5cm。"""
        FINAL_POS, _ = self.cube.get_cube_by_id(0).get_cube_pose()
        TCP_POS = self.arm.get_tcp_pose()["pos"]
        LIFT = float(FINAL_POS[2] - initial_cube_pos[2])
        DIST = float(np.linalg.norm(np.asarray(FINAL_POS) - np.asarray(TCP_POS)))
        return {
            "ok": True,
            "grasp_success": bool(LIFT >= GRASP_MIN_LIFT_M and DIST <= GRASP_MAX_TCP_M),
            "cube_lift_m": round(LIFT, 4),
            "tcp_distance_m": round(DIST, 4),
            "cube_pos": [round(float(v), 4) for v in FINAL_POS],
        }
    #endregion


def _yaw_quaternion(yaw_rad: float) -> list[float]:
    """绕世界 Z 的 yaw 转四元数 (w, x, y, z)。"""
    return [math.cos(yaw_rad / 2.0), 0.0, 0.0, math.sin(yaw_rad / 2.0)]
