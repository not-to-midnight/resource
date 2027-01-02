import math
import os
import random
import sys
import threading
import time
from typing import Any, Callable, Optional

import numpy as np

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from function.LogicSystem import BaseService, LogicSystem
from function.TaskHandle import TaskHandle
from function.TaskSystem import TaskSystem

from simulate.arm_simulate.arm_actor import GRIPPER_MAX_M
from simulate.arm_simulate.arm_manager import ArmSimulateManager
from simulate.config import (
    AUTO_COLLECT,
    AUTO_COLLECT_COUNT,
    HEIGHT,
    HOVER_PERTURB_ENABLE,
    HOVER_PERTURB_SETTLE_S,
    HOVER_PERTURB_XY_M,
    HOVER_PERTURB_YAW_DEG,
    HOVER_PERTURB_Z_M,
    IK_APPROACH_OPEN_MM,
    IK_GRASP_LIFT_M,
    IK_GRASP_TCP_BELOW_M,
    IK_INITIAL_GRIPPER_MM,
    IK_PREGRASP_HOVER_M,
    POLICY_EXEC_STEPS,
    POLICY_MAX_STEPS,
    WIDTH,
)
from simulate.cube_simulate.cube_simulate_manager import CubeSimulateManager
from simulate.monitor_simulate.monitor_simulate_manager import MonitorSimulateManager

#region 常量
GRASP_STAGES: tuple[str, ...] = ("hover", "descend", "close", "lift")
GRASP_TASK_NAME: str = "start_ik_simulate-run"  # 与技能名同名：f"{skill}-run"
RECORD_KIND_GRASP: str = "grasp"  # IK 抓取录制的记录类型
RECORD_KIND_POLICY: str = "policy"  # ACT 抓取录制的记录类型
GRIPPER_MAX_MM: float = GRIPPER_MAX_M * 1000.0  # 夹爪最大开口（毫米），与训练数据归一化同一基准
POLICY_START_MAX_DEG: float = 2.0  # 首帧目标与当前姿态的最大允许偏差，超过则先平滑过渡
POLICY_MAX_STEP_DEG: float = 4.0  # 单帧最大关节变化（30fps 约 120°/s），防止策略输出跳变

# 扫描方位（底座角，度）：整圈 8 档，相邻 45°。
# 腕部相机 fovy=70°（水平约 86°），右侧约四分之一画面被夹爪支架遮挡，
# 有效视野约 62°，因此 45° 一档仍然保证相邻构型有重叠。
SCAN_AZIMUTHS: list[float] = [
    -157.5, -112.5, -67.5, -22.5, 22.5, 67.5, 112.5, 157.5,
]

# 每档两种俯仰（第 2~6 关节）：近景俯视覆盖近处地面与坑底，远景斜视覆盖台阶与外圈。
SCAN_TILTS: tuple[list[float], ...] = (
    [-40.0, -40.0, 10.0, 0.0, 0.0],
    [-40.0, -60.0, 10.0, 0.0, 0.0],
)

# 初始观察位：底座回正、腕部朝下看正前方，扫描结束时回到这里便于抓取前确认。
OBSERVE_POSE: list[float] = [0.0, -20.0, -60.0, 0.0, 20.0, 0.0]

# 腕部画面里被夹爪支架挡住的区域（归一化图像坐标，左上角 (0,0)，右下角 (1,1)）。
# 实测遮挡带从 x≈490/640 开始，取 0.74 留一点余量；整条右侧带一律视为被挡。
OCCLUDED_POLYGONS: list[list[tuple[float, float]]] = [
    [(0.74, 0.0), (1.0, 0.0), (1.0, 1.0), (0.74, 1.0)],
]

SCAN_JITTER_DEG: float = 6.0  # 每个关节独立扰动，产生不同方位、俯仰和观察高度
SCAN_SETTLE_S: float = 0.2  # 轨迹结束后多等一会儿，让仿真把相机位姿更新到位

# 以方块为中心的扫描：方位取「方块方位 ± 小偏移」，构型只在小范围内扰动，
# 保证每集起始观测姿态接近（差异不大），同一条示范不至于分布过散。
CUBE_SCAN_OFFSETS_DEG: tuple[float, ...] = (-18.0, -9.0, 0.0, 9.0, 18.0)
CUBE_SCAN_JITTER_DEG: float = 2.0  # 比整圈扫描小得多：只要扰动，不要跑到别的方位
CUBE_SCAN_TILT: list[float] = [-42.0, -45.0, 10.0, 0.0, 0.0]
GRASP_MIN_LIFT_M: float = 0.04  # 方块相对抓取前至少抬高 4cm
GRASP_MAX_TCP_DISTANCE_M: float = 0.05  # 方块中心与 TCP 最大允许距离
GRASP_VERIFY_SETTLE_S: float = 0.3  # 复查前等待，排除瞬时弹起
WRIST_CAM: str = "wrist_cam"
ZONE_EDGE: float = 0.33  # 归一化水平坐标的分区边界
#endregion


class GraspSimulateManager(BaseService):
    """抓取流程与循环采集调度（由 LogicSystem 驱动生命周期）。"""

    #region 生命周期
    def __init__(self) -> None:
        self._running: bool = False

    def init(self) -> None:
        self.start()
        if AUTO_COLLECT:  # 采集实例启动即自动循环抓取并录制，无需网页点击
            print(f"[GraspSimulate] 自动采集已启动，循环上限 {AUTO_COLLECT_COUNT} 次")
            self.start_loop(AUTO_COLLECT_COUNT, record=True)

    def unload(self) -> None:
        self.stop()

    def start(self) -> None:
        if self._running:
            return
        self._running = True

    def stop(self) -> None:
        self._running = False
        TASK_SYSTEM = TaskSystem.getInstance()
        for NAME in (GRASP_TASK_NAME, "grasp-loop"):
            TASK_SYSTEM.stop_task(NAME, timeout_s=1.0)
    #endregion

    #region 查询
    @property
    def arm(self) -> ArmSimulateManager:
        """机械臂业务管理器：IK 与轨迹的真正执行者。"""
        return LogicSystem.getInstance().get(ArmSimulateManager)

    def cube_in_wrist_view(self) -> dict[str, Any]:
        """方块中心是否落在腕部画面内（视锥裁剪 + 支架遮挡屏蔽），返回可见性与水平分区。"""
        import mujoco

        from simulate.env_simulate.env_simulate_manager import EnvSimulateManager

        ENV = LogicSystem.getInstance().get(EnvSimulateManager).actor
        MODEL, DATA = ENV.model, ENV.data
        CUBE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_state()
        RADIUS = CUBE["size_mm"] / 2000.0  # 半边长，米

        with ENV.sim_lock:
            mujoco.mj_forward(MODEL, DATA)  # 用当前关节角刷新相机世界位姿
            CAM_ID = int(mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_CAMERA, WRIST_CAM))
            CAM_POS = [float(v) for v in DATA.cam_xpos[CAM_ID]]
            CAM_MAT = [[float(DATA.cam_xmat[CAM_ID][R * 3 + C]) for C in range(3)] for R in range(3)]
            FOVY = float(MODEL.cam_fovy[CAM_ID])

        VISIBLE, NORM_X, NORM_Y = _point_in_frustum(CAM_POS, CAM_MAT, FOVY, WIDTH / HEIGHT, CUBE["pos"], RADIUS)
        if not VISIBLE or _occluded(NORM_X, NORM_Y):
            return {"visible": False, "zone": "none"}
        if NORM_X < -ZONE_EDGE:
            return {"visible": True, "zone": "left"}
        if NORM_X > ZONE_EDGE:
            return {"visible": True, "zone": "right"}
        return {"visible": True, "zone": "center"}
    #endregion

    #region 扫描
    def scan_for_cube(
        self,
        stop_event: threading.Event,
        check_visible: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """转到每个扫描构型并调用一次可见性判断，找到即返回。

        每次调用都沿连续方位扫描高低俯仰，并扰动各关节，使实际观察角度与高度持续变化。
        check_visible 由调用方提供：仿真传几何判断，真机传 VLM 判断。
        """
        ARM = self.arm
        POSES = _scan_order()
        try:
            for INDEX, POSE in enumerate(POSES):
                if stop_event.is_set():
                    return _cancelled(INDEX)

                MOVED = ARM.move_to_joints(POSE)
                if not MOVED.get("ok"):
                    return {"ok": False, "found": False, "scanned": INDEX, "reason": MOVED.get("reason", "关节移动失败")}
                if stop_event.wait(MOVED["duration_s"] + SCAN_SETTLE_S):
                    ARM.cancel_trajectory()  # 打断在途轨迹，避免停止后还在转
                    return _cancelled(INDEX)

                VERDICT = check_visible()
                if not VERDICT["visible"]:
                    continue

                return {
                    "ok": True,
                    "found": True,
                    "index": INDEX,
                    "qpos": [round(math.degrees(v), 1) for v in ARM.actor.get_arm_qpos()],
                    "zone": VERDICT["zone"],
                    "scanned": INDEX + 1,
                }
            return {"ok": True, "found": False, "scanned": len(POSES)}
        finally:
            ARM.cancel_trajectory()  # 异常/提前返回时别留下还在转的轨迹

    def scan_around_cube(
        self,
        stop_event: threading.Event,
        check_visible: Callable[[], dict[str, Any]],
    ) -> dict[str, Any]:
        """以方块方位为中心做小范围扫描，找到即返回。

        与 scan_for_cube 的整圈固定构型不同，这里的候选位姿由方块当前方位算出，
        只在「方块方位 ± 18°」与俯仰/腕部小扰动之间变化：
        起点始终朝方块方向，每集的初始观测姿态差异很小。
        """
        ARM = self.arm
        POSES = _cube_scan_order()
        try:
            for INDEX, POSE in enumerate(POSES):
                if stop_event.is_set():
                    return _cancelled(INDEX)

                MOVED = ARM.move_to_joints(POSE)
                if not MOVED.get("ok"):
                    return {"ok": False, "found": False, "scanned": INDEX, "reason": MOVED.get("reason", "关节移动失败")}
                if stop_event.wait(MOVED["duration_s"] + SCAN_SETTLE_S):
                    ARM.cancel_trajectory()
                    return _cancelled(INDEX)

                VERDICT = check_visible()
                if not VERDICT["visible"]:
                    continue

                return {
                    "ok": True,
                    "found": True,
                    "index": INDEX,
                    "qpos": [round(math.degrees(v), 1) for v in ARM.actor.get_arm_qpos()],
                    "zone": VERDICT["zone"],
                    "scanned": INDEX + 1,
                    "mode": "around_cube",
                }
            return {"ok": True, "found": False, "scanned": len(POSES), "mode": "around_cube"}
        finally:
            ARM.cancel_trajectory()
    #endregion

    #region IK 抓取
    def move_to_cube(self, gripper_mm: Optional[float] = None, record: bool = False) -> dict[str, Any]:
        """IK 四段抓取（悬停 → 下降 → 夹紧 → 抬升），交后台线程执行。"""
        CLOSE_MM = gripper_mm if gripper_mm is not None else IK_INITIAL_GRIPPER_MM
        SOLUTION = self._solve_hover(self.arm.actor)
        if not SOLUTION["ok"]:
            return {"ok": False, "stage": "descend", "reason": SOLUTION["reason"]}

        STOP_EVENT = threading.Event()
        RESULT: dict[str, Any] = {"ok": True, "stages": list(GRASP_STAGES)}

        def run() -> None:
            self._ik_grasp_task(STOP_EVENT, RESULT, SOLUTION, CLOSE_MM, record)

        TaskSystem.getInstance().submit(TaskHandle(GRASP_TASK_NAME, run, STOP_EVENT))
        return RESULT

    def _ik_grasp_task(
        self,
        stop_event: threading.Event,
        result: dict[str, Any],
        solution: dict[str, Any],
        close_mm: float,
        record: bool,
    ) -> None:
        """IK 抓取线程体：对齐悬停位后按下降、夹紧、抬升依次执行并回填结果。"""
        ARM = self.arm
        ARM_ACTOR = ARM.actor
        CUBE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_by_id(0)
        INITIAL_CUBE_POS, _ = CUBE.get_cube_pose()
        if not ARM_ACTOR.begin_motion():
            result.update(ok=False, reason="已有运动在执行")
            return

        MONITOR: Optional[MonitorSimulateManager] = None
        RECORD_ID: Optional[str] = None
        try:
            if self._move_to_hover(stop_event, solution):
                result.update(ok=False, reason="已停止")
                return
            # 录制起点固定在悬停位：方块相对相机的位姿每集一致，
            # ACT 只学「下降 → 夹紧 → 抬升」，转底座找方位交给 IK
            if record:
                if HOVER_PERTURB_ENABLE and self._perturb_hover(stop_event, solution):
                    result.update(ok=False, reason="已停止")
                    return
                MONITOR, RECORD_ID = self._start_record(RECORD_KIND_GRASP, result)

            Q_NOW = np.array(ARM_ACTOR.get_arm_qpos(), dtype=float)
            DURATION = ARM.start_trajectory(ARM_ACTOR, Q_NOW, solution["q_grasp"], release_on_finish=False)
            if stop_event.wait(DURATION + 0.2):
                result.update(ok=False, reason="已停止")
                return

            ARM_ACTOR.set_gripper_mm(close_mm)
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
            Q_LIFT = SOLVE_LIFT["_q_goal"].copy() if SOLVE_LIFT.get("ok") else solution["q_hover"]
            Q_NOW = np.array(ARM_ACTOR.get_arm_qpos(), dtype=float)
            DURATION = ARM.start_trajectory(ARM_ACTOR, Q_NOW, Q_LIFT, release_on_finish=False)
            if stop_event.wait(DURATION + 0.2):
                result.update(ok=False, reason="已停止")
                return
            if stop_event.wait(GRASP_VERIFY_SETTLE_S):
                result.update(ok=False, reason="已停止")
                return

            result.update(self._measure_grasp(INITIAL_CUBE_POS))
            result.update(final_pos=solution["lift_pos"])
        except Exception as e:
            result.update(ok=False, reason=str(e))
        finally:
            ARM.cancel_trajectory()
            self._finish_record(MONITOR, RECORD_ID, result)
            ARM_ACTOR.end_motion()

    def wait_grasp_done(self, stop_event: threading.Event, timeout_s: float = 60.0) -> dict[str, Any]:
        """等待最近一次抓取线程结束；期间响应 stop_event，返回是否成功/被取消/超时。"""
        TASKS = TaskSystem.getInstance()
        DEADLINE = time.monotonic() + timeout_s
        while True:
            if stop_event.is_set():
                TASKS.stop_task(GRASP_TASK_NAME, timeout_s=0)
                return {"ok": False, "cancelled": True, "reason": "已停止"}
            try:
                HANDLE = TASKS.get_task_by_name(GRASP_TASK_NAME)
            except KeyError:
                HANDLE = None
            if HANDLE is not None and HANDLE.done:
                if not HANDLE.ok:
                    return {"ok": False, "reason": HANDLE.error or "抓取线程异常"}
                return {"ok": True}
            if time.monotonic() > DEADLINE:
                TASKS.stop_task(GRASP_TASK_NAME, timeout_s=0)
                return {"ok": False, "reason": f"抓取超时 {timeout_s:.0f}s"}
            if stop_event.wait(0.05):
                TASKS.stop_task(GRASP_TASK_NAME, timeout_s=0)
                return {"ok": False, "cancelled": True, "reason": "已停止"}
    #endregion

    #region ACT 抓取
    def grasp_with_policy(
        self,
        stop_event: Optional[threading.Event] = None,
        record: bool = False,
        checkpoint: Optional[str] = None,
        max_steps: int = POLICY_MAX_STEPS,
        hover_m: float = IK_PREGRASP_HOVER_M,
        align_hover: bool = True,
    ) -> dict[str, Any]:
        """ACT 闭环抓取：先对齐悬停位，再由策略逐帧接管下降、夹紧与抬升。

        hover_m 需与该模型训练数据一致：扫描方案 8cm，固定位方案 15cm。
        align_hover=False 表示机械臂已经停在训练起点（固定位方案），不要再解一次悬停位。
        """
        from simulate.policy_simulate.policy_simulate_manager import PolicySimulateManager

        POLICY = LogicSystem.getInstance().get(PolicySimulateManager)
        if checkpoint:
            POLICY.set_checkpoint(checkpoint)

        STOP = stop_event if stop_event is not None else threading.Event()
        RESULT: dict[str, Any] = {"ok": True, "mode": "policy", "checkpoint": POLICY.checkpoint}
        if not align_hover:
            return self._policy_grasp_task(STOP, RESULT, None, max_steps, record)
        SOLUTION = self._solve_hover(self.arm.actor, hover_m=hover_m)
        if not SOLUTION["ok"]:
            RESULT.update(ok=False, reason=f"对齐悬停位失败：{SOLUTION['reason']}")
            return RESULT
        return self._policy_grasp_task(STOP, RESULT, SOLUTION, max_steps, record)

    def _policy_grasp_task(
        self,
        stop_event: threading.Event,
        result: dict[str, Any],
        solution: Optional[dict[str, Any]],
        max_steps: int,
        record: bool,
    ) -> dict[str, Any]:
        """ACT 抓取线程体：每渲染一帧腕部画面推理一次，驱动机械臂直到方块被抬起。

        solution 为 None 表示机械臂已停在训练起点（固定位方案），跳过对齐悬停位。
        """
        from simulate.policy_simulate.policy_simulate_manager import PolicySimulateManager

        ARM = self.arm
        ARM_ACTOR = ARM.actor
        POLICY = LogicSystem.getInstance().get(PolicySimulateManager)
        CUBE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_by_id(0)
        INITIAL_CUBE_POS, _ = CUBE.get_cube_pose()
        if not ARM_ACTOR.begin_motion():
            result.update(ok=False, reason="已有运动在执行")
            return result

        MONITOR: Optional[MonitorSimulateManager] = None
        RECORD_ID: Optional[str] = None
        try:
            if solution is not None and self._move_to_hover(stop_event, solution):
                result.update(ok=False, reason="已停止")
                return result
            if record:
                MONITOR, RECORD_ID = self._start_record(RECORD_KIND_POLICY, result)

            # ACT 内部按 chunk 缓存动作；不清空会先把上一回合剩余动作执行完
            POLICY.reset()
            LAST_FRAME = b""
            STEPS = 0
            for STEP in range(max_steps):
                FRAME = b""
                while not stop_event.is_set():
                    CANDIDATE = ARM_ACTOR.get_frame("wrist")
                    if CANDIDATE and CANDIDATE != LAST_FRAME:
                        FRAME = CANDIDATE
                        break
                    stop_event.wait(0.005)
                if not FRAME:
                    result.update(ok=False, reason="已停止")
                    return result
                LAST_FRAME = FRAME
                STEPS = STEP + 1

                if STEP > 0 and STEP % POLICY_EXEC_STEPS == 0:
                    # 只执行 chunk 前若干步就重新规划，避免长开环漂移
                    POLICY.reset()

                ACTION = POLICY.predict(_policy_state(ARM_ACTOR), _decode_wrist(FRAME))
                TARGET_DEG = [math.degrees(value) for value in ACTION[:6]]
                GRIP_MM = max(0.0, min(1.0, ACTION[6])) * GRIPPER_MAX_MM

                if STEP == 0:
                    # 首帧目标可能离当前姿态很远，偏差过大时先按正常速度过渡过去
                    Q_CURRENT = np.array(ARM_ACTOR.get_arm_qpos(), dtype=float)
                    Q_GOAL = np.radians(np.asarray(TARGET_DEG, dtype=float))
                    DELTA_DEG = float(np.degrees(np.abs(Q_GOAL - Q_CURRENT).max()))
                    ARM.set_gripper(GRIP_MM)
                    if DELTA_DEG > POLICY_START_MAX_DEG:
                        DURATION = ARM.start_trajectory(ARM_ACTOR, Q_CURRENT, Q_GOAL, release_on_finish=False)
                        if stop_event.wait(DURATION + 0.1):
                            result.update(ok=False, reason="已停止")
                            return result
                        continue
                else:
                    # 单帧最大变化量限幅，避免策略输出跳变把机械臂甩出去
                    TARGET_DEG = _clamp_step(
                        [math.degrees(value) for value in ARM_ACTOR.get_arm_qpos()],
                        TARGET_DEG,
                        POLICY_MAX_STEP_DEG,
                    )

                ARM.set_motion_angles(*TARGET_DEG)
                ARM.set_gripper(GRIP_MM)

                if CUBE.get_cube_pose()[0][2] - INITIAL_CUBE_POS[2] >= GRASP_MIN_LIFT_M:
                    break  # 已抬起，策略没有终止信号，由物理结果提前收尾

            if stop_event.wait(GRASP_VERIFY_SETTLE_S):
                result.update(ok=False, reason="已停止")
                return result
            result.update(self._measure_grasp(INITIAL_CUBE_POS))
            result.update(steps=STEPS)
            return result
        except Exception as e:
            result.update(ok=False, reason=str(e))
            return result
        finally:
            ARM.cancel_trajectory()
            self._finish_record(MONITOR, RECORD_ID, result)
            ARM_ACTOR.end_motion()
    #endregion

    #region 循环采集
    def start_loop(self, count: int = 10, record: bool = False) -> dict[str, Any]:
        """循环 N 次：随机 cube → 抓取；record=True 时每轮都落一条 monitor 记录。"""
        if TaskSystem.getInstance().is_running("grasp-loop"):
            return {"ok": False, "reason": "循环已在执行"}

        STOP_EVENT = threading.Event()

        def run() -> None:
            self._loop_run(STOP_EVENT, count, record)

        HANDLE = TaskHandle("grasp-loop", run, STOP_EVENT)
        TaskSystem.getInstance().submit(HANDLE)
        return {"ok": True, "count": count, "recording": record}

    def stop_loop(self) -> dict[str, Any]:
        TaskSystem.getInstance().stop_task("grasp-loop", timeout_s=1.0)
        return {"ok": True, "loop": False}

    def _wait_motion_idle(
        self,
        stop_event: threading.Event,
        start_timeout_s: float = 5.0,
        timeout_s: float = 60.0,
    ) -> bool:
        """等待机械臂先进入运动再回到空闲；返回 True 表示中途被停止。"""
        ARM_ACTOR = self.arm.actor
        WAITED = 0.0
        while not ARM_ACTOR.motion_busy and WAITED < start_timeout_s:
            if stop_event.wait(0.05):
                return True
            WAITED += 0.05
        WAITED = 0.0
        while ARM_ACTOR.motion_busy and WAITED < timeout_s:
            if stop_event.wait(0.2):
                return True
            WAITED += 0.2
        return False

    def _loop_run(
        self,
        stop_event: threading.Event,
        count: int,
        record: bool,
    ) -> None:
        """循环体：randomize_cube → 以方块为中心扫描 → 抓取；录制只发生在抓取阶段。"""
        for _ in range(count):
            if stop_event.is_set():
                return
            LogicSystem.getInstance().get(CubeSimulateManager).randomize_cube()
            SCAN = self.scan_around_cube(stop_event, self.cube_in_wrist_view)
            if stop_event.is_set():
                return
            if not SCAN.get("found"):
                continue  # 这一轮扫不到方块，直接换下一个随机位置
            self.move_to_cube(record=record)
            if self._wait_motion_idle(stop_event):
                return
    #endregion

    #region 抓取共用步骤
    def _solve_hover(self, arm_actor: Any, hover_m: float = IK_PREGRASP_HOVER_M) -> dict[str, Any]:
        """解抓取位与悬停位：先解抓取位，再由它向上连续解出悬停位，保证同一构型分支。

        hover_m 是悬停高度：扫描方案 8cm；固定位方案训练数据用 15cm，推理时要对齐。
        """
        ARM = self.arm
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
        GRASP_POS = [POS[0], POS[1], POS[2] - IK_GRASP_TCP_BELOW_M]
        HOVER_POS = [GRASP_POS[0], GRASP_POS[1], GRASP_POS[2] + hover_m]
        LIFT_POS = [GRASP_POS[0], GRASP_POS[1], GRASP_POS[2] + IK_GRASP_LIFT_M]

        SOLVE_GRASP = ARM.solve_to_pose(arm_actor, GRASP_POS, GRASP_ROT, gripper_mm=None)
        if not SOLVE_GRASP.get("ok"):
            return {"ok": False, "reason": SOLVE_GRASP.get("reason", f"抓取位姿不可达：{GRASP_POS}")}
        Q_GRASP = SOLVE_GRASP["_q_goal"].copy()
        SOLVE_HOVER = ARM.solve_along_line(arm_actor, Q_GRASP, GRASP_POS, HOVER_POS, GRASP_ROT)
        if not SOLVE_HOVER.get("ok"):
            return {"ok": False, "reason": SOLVE_HOVER.get("reason", "悬停位姿不可达")}
        return {
            "ok": True,
            "q_grasp": Q_GRASP,
            "q_hover": SOLVE_HOVER["_q_goal"].copy(),
            "grasp_pos": GRASP_POS,
            "grasp_rot": GRASP_ROT,
            "hover_pos": HOVER_POS,
            "lift_pos": LIFT_POS,
        }

    def _move_to_hover(self, stop_event: threading.Event, solution: dict[str, Any]) -> bool:
        """张开夹爪移到悬停位；返回 True 表示中途被停止。"""
        ARM = self.arm
        ARM.actor.set_gripper_mm(IK_APPROACH_OPEN_MM)
        Q_NOW = np.array(ARM.actor.get_arm_qpos(), dtype=float)
        DURATION = ARM.start_trajectory(ARM.actor, Q_NOW, solution["q_hover"], release_on_finish=False)
        return stop_event.wait(DURATION + 0.2)

    def _perturb_hover(self, stop_event: threading.Event, solution: dict[str, Any]) -> bool:
        """开录前在悬停位附近加小范围随机扰动；返回 True 表示中途被停止。

        位置 ±1.5cm、高度 ±1cm、绕世界 Z 的 yaw ±8°，仍稳稳压在方块上方，
        但每集起始观测不同，避免模型只记住一条固定轨迹。
        """
        ARM = self.arm
        ACTOR = ARM.actor
        TARGET_POS = [
            solution["hover_pos"][0] + random.uniform(-HOVER_PERTURB_XY_M, HOVER_PERTURB_XY_M),
            solution["hover_pos"][1] + random.uniform(-HOVER_PERTURB_XY_M, HOVER_PERTURB_XY_M),
            solution["hover_pos"][2] + random.uniform(-HOVER_PERTURB_Z_M, HOVER_PERTURB_Z_M),
        ]
        TARGET_ROT = _rz(math.radians(random.uniform(-HOVER_PERTURB_YAW_DEG, HOVER_PERTURB_YAW_DEG))) @ solution["grasp_rot"]
        SOLVE = ARM.solve_along_line(ACTOR, solution["q_hover"], solution["hover_pos"], TARGET_POS, TARGET_ROT)
        if not SOLVE.get("ok"):
            print(f"[GraspSimulate] 悬停位扰动不可达，保持原悬停位: {SOLVE.get('reason')}")
            return False

        Q_NOW = np.array(ACTOR.get_arm_qpos(), dtype=float)
        DURATION = ARM.start_trajectory(ACTOR, Q_NOW, SOLVE["_q_goal"].copy(), release_on_finish=False)
        if stop_event.wait(DURATION + HOVER_PERTURB_SETTLE_S):
            return True
        return False

    def _start_record(
        self,
        kind: str,
        result: dict[str, Any],
    ) -> tuple[MonitorSimulateManager, str]:
        """开始录制当前运动；返回 monitor 与记录 id。"""
        MONITOR = LogicSystem.getInstance().get(MonitorSimulateManager)
        CUBE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_by_id(0)
        RECORD_ID = MONITOR.start_recording(
            {
                "kind": kind,
                "checkpoint": result.get("checkpoint"),
                "stages": list(result.get("stages", [])),
            },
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
        """结束录制并把验收结果写进记录。"""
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
        """按抬升高度与 TCP 距离判定抓取是否成功。"""
        CUBE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_by_id(0)
        FINAL_CUBE_POS, _ = CUBE.get_cube_pose()
        TCP_POS = self.arm.get_tcp_pose()["pos"]
        CUBE_LIFT_M = FINAL_CUBE_POS[2] - initial_cube_pos[2]
        TCP_DISTANCE_M = float(np.linalg.norm(np.asarray(FINAL_CUBE_POS) - np.asarray(TCP_POS)))
        return {
            "ok": True,
            "grasp_success": bool(
                CUBE_LIFT_M >= GRASP_MIN_LIFT_M and TCP_DISTANCE_M <= GRASP_MAX_TCP_DISTANCE_M
            ),
            "cube_lift_m": round(CUBE_LIFT_M, 4),
            "tcp_distance_m": round(TCP_DISTANCE_M, 4),
        }
    #endregion


#region 模块级工具
def _clamp_step(current_deg: list[float], target_deg: list[float], max_step_deg: float) -> list[float]:
    """把单帧关节变化限制在 max_step_deg 内，策略输出再离谱也不会瞬间甩过去。"""
    CLAMPED: list[float] = []
    for CURRENT, TARGET in zip(current_deg, target_deg):
        DELTA = max(-max_step_deg, min(max_step_deg, TARGET - CURRENT))
        CLAMPED.append(CURRENT + DELTA)
    return CLAMPED


def _policy_state(arm_actor: Any) -> np.ndarray:
    """当前 7 维 state：6 关节弧度 + 夹爪归一化开度（与训练数据同一口径）。"""
    STATE = arm_actor.get_state()
    VALUES = [float(value) for value in STATE["angles_rad"]]
    VALUES.append(float(STATE["gripper_m"]) / GRIPPER_MAX_M)
    return np.asarray(VALUES, dtype=np.float32)


def _decode_wrist(jpeg: bytes) -> Any:
    """腕部 JPEG 转 HWC RGB，供策略直接使用。"""
    import io

    from PIL import Image

    with Image.open(io.BytesIO(jpeg)) as IMAGE:
        return np.array(IMAGE.convert("RGB"), dtype=np.uint8)


def _scan_order() -> list[list[float]]:
    """生成连续的多视角扫描序列，并随机改变起始端、高低层先后和关节角度。"""
    AZIMUTHS = list(SCAN_AZIMUTHS)
    if random.choice((True, False)):
        AZIMUTHS.reverse()
    TILTS = random.sample(SCAN_TILTS, len(SCAN_TILTS))
    POSES: list[list[float]] = []
    for LAYER_INDEX, TILT in enumerate(TILTS):
        LAYER_AZIMUTHS = AZIMUTHS if LAYER_INDEX % 2 == 0 else reversed(AZIMUTHS)
        for AZ in LAYER_AZIMUTHS:
            BASE_POSE = [AZ, *TILT]
            POSES.append([
                ANGLE + random.uniform(-SCAN_JITTER_DEG, SCAN_JITTER_DEG)
                for ANGLE in BASE_POSE
            ])
    POSES.append(list(OBSERVE_POSE))
    return POSES


def _cube_scan_order() -> list[list[float]]:
    """以方块方位为中心生成扫描序列：候选取「方块方位 ± 小偏移」，只做小扰动。"""
    CUBE_STATE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_state()
    CUBE_AZIMUTH = math.degrees(math.atan2(CUBE_STATE["pos"][1], CUBE_STATE["pos"][0]))
    POSES: list[list[float]] = []
    for OFFSET in CUBE_SCAN_OFFSETS_DEG:
        BASE_POSE = [CUBE_AZIMUTH + OFFSET, *CUBE_SCAN_TILT]
        POSES.append([
            ANGLE + random.uniform(-CUBE_SCAN_JITTER_DEG, CUBE_SCAN_JITTER_DEG)
            for ANGLE in BASE_POSE
        ])
    return POSES


def _rz(angle_rad: float) -> np.ndarray:
    """绕世界 Z 轴的旋转矩阵，用于给抓取姿态叠一个小的 yaw 扰动。"""
    C, S = math.cos(angle_rad), math.sin(angle_rad)
    return np.array([[C, -S, 0.0], [S, C, 0.0], [0.0, 0.0, 1.0]])


def _point_in_frustum(
    cam_pos: list[float],
    cam_mat: list[list[float]],
    fovy_deg: float,
    aspect: float,
    point: list[float],
    radius_m: float = 0.0,
) -> tuple[bool, float, float]:
    """纯数学视锥裁剪。

    相机系约定：x 向右、y 向上、z 向后（相机朝 -z 看）。
    返回 (是否在视锥内, 归一化水平坐标, 归一化垂直坐标)；
    两者 -1 为左/下边缘、+1 为右/上边缘，超出 ±1 即出画面。
    """
    REL = [point[i] - cam_pos[i] for i in range(3)]
    # 世界 → 相机：LOCAL = R^T · REL
    LOCAL = [
        sum(cam_mat[R][C] * REL[R] for R in range(3))
        for C in range(3)
    ]
    DEPTH = -LOCAL[2]
    if DEPTH <= 1e-6:  # 在相机背后或贴在镜头上
        return False, 0.0, 0.0

    HALF_H = DEPTH * math.tan(math.radians(fovy_deg) / 2.0)
    HALF_W = HALF_H * aspect
    INSIDE = abs(LOCAL[0]) <= HALF_W + radius_m and abs(LOCAL[1]) <= HALF_H + radius_m
    return INSIDE, LOCAL[0] / HALF_W, LOCAL[1] / HALF_H


def _occluded(norm_x: float, norm_y: float) -> bool:
    """归一化画面坐标 (x 右正、y 上正) 是否落在被夹爪支架遮挡的区域内（射线法）。"""
    U = (norm_x + 1.0) / 2.0
    V = (1.0 - norm_y) / 2.0  # 图像坐标 y 向下
    for POLYGON in OCCLUDED_POLYGONS:
        INSIDE = False
        J = len(POLYGON) - 1
        for I in range(len(POLYGON)):
            UI, VI = POLYGON[I]
            UJ, VJ = POLYGON[J]
            if (VI > V) != (VJ > V) and U < (UJ - UI) * (V - VI) / (VJ - VI) + UI:
                INSIDE = not INSIDE
            J = I
        if INSIDE:
            return True
    return False


def _cancelled(scanned: int) -> dict[str, Any]:
    return {
        "ok": False,
        "found": False,
        "cancelled": True,
        "scanned": scanned,
        "reason": "扫描被取消",
    }
#endregion
