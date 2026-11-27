"""ArmSimulateManager：myCobot 280 Pi 仿真业务入口。

职责：创建并持有 ArmActor，对外提供机械臂运动、IK 与抓取业务接口。
机械臂的全部状态都在 ArmActor 里，本类只做业务编排。
"""

import math
import os
import sys
import threading
import time
from typing import Any, Optional

import mujoco
import numpy as np

# 把 script/ 加进 sys.path，这样 simulate/ 和 function/ 都可见
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from function.LogicSystem import BaseService, LogicSystem

from simulate import config as _C
from simulate.arm_simulate.arm_actor import JOINT_LIMIT_RAD, ArmActor
from simulate.arm_simulate.motion.ik import dls_ik, mujoco_forward
from simulate.cube_simulate.cube_simulate_manager import CubeSimulateManager
from simulate.env_simulate.env_simulate_manager import EnvSimulateManager
from simulate.monitor_simulate.monitor_simulate_manager import MonitorSimulateManager


class ArmSimulateManager(BaseService):
    """myCobot 280 Pi 仿真业务管理器（由 LogicSystem 驱动生命周期）。"""

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._actor: Optional[ArmActor] = None
        self._running: bool = False
        self._task_stop_event: threading.Event = threading.Event()
        self._traj_thread: Optional[threading.Thread] = None
        self._traj_cancel: Optional[threading.Event] = None

    def init(self, *args: Any, **kwargs: Any) -> None:
        self.start()

    def unload(self) -> None:
        self.stop()

    def start(self) -> None:
        if self._running:
            return
        self._task_stop_event.clear()
        self.actor
        self._running = True

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self._task_stop_event.set()
        if self._traj_cancel is not None:
            self._traj_cancel.set()
        if self._traj_thread is not None:
            self._traj_thread.join(timeout=1.0)
            self._traj_thread = None
        self.actor.reset()
        print("[ArmSimulate] 已停止")

    # ---------- Set ----------
    def set_angles(self, *angles_deg: float) -> None:
        self.actor.set_angles(*angles_deg)

    def set_gripper(self, mm: float) -> None:
        self.actor.set_gripper_mm(mm)

    # ---------- Get ----------
    @property
    def actor(self) -> ArmActor:
        """机械臂实体；未启动时按需创建，便于提前下发指令。"""
        if self._actor is None:
            self._actor = ArmActor()
        return self._actor

    def get_state(self) -> dict[str, Any]:
        STATE = self.actor.get_state()
        return STATE

    # ---------- 其他 ----------
    def reset(self) -> None:
        self.set_angles(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.set_gripper(0.0)

        LogicSystem.getInstance().get(CubeSimulateManager).reset()


    def move_to_pose(
        self,
        pos: Any,
        rot: Optional[Any] = None,
        gripper_mm: Optional[float] = None,
        max_iter: int = 200,
    ) -> dict[str, Any]:
        ACTOR = self.actor
        if not ACTOR.begin_motion():
            return {
                "ok": False,
                "busy": True,
                "reason": "已有运动在执行，禁止并发 IK / 手动控制",
            }
        try:
            RESULT = self._solve_to_pose(ACTOR, pos, rot, gripper_mm, max_iter)
        except Exception:
            ACTOR.end_motion()
            raise
        if not RESULT.get("ok"):
            ACTOR.end_motion()
            return RESULT
        # 解算成功：不直接跳到终点角，交给轨迹线程平滑插值过去，
        # 运动控制权由轨迹线程在结束时释放（期间手动/并发 IK 仍被禁止）
        Q_START = RESULT.pop("_q_start")
        Q_GOAL = RESULT.pop("_q_goal")
        RESULT["duration_s"] = self._start_trajectory(ACTOR, Q_START, Q_GOAL)
        return RESULT

    def _start_trajectory(
        self,
        actor: "ArmActor",
        q_start: np.ndarray,
        q_goal: np.ndarray,
        release_on_finish: bool = True,
    ) -> float:
        DELTA = np.abs(q_goal - q_start)
        DURATION = min(6.0, max(0.8, float(DELTA.max()) / math.radians(60)))
        self._traj_cancel = threading.Event()
        CANCEL = self._traj_cancel

        def run():
            try:
                STEPS = max(1, int(DURATION * 30))#30HZ，乘积得出一共要进行几次运算
                for i in range(1, STEPS + 1):
                    if CANCEL.is_set() or self._task_stop_event.is_set():
                        return
                    t = i / STEPS
                    s = t * t * (3 - 2 * t)  # smoothstep，起止无冲击
                    q = q_start + (q_goal - q_start) * s#插值！！
                    actor.set_angles(*[math.degrees(v) for v in q], _from_ik=True)
                    time.sleep(DURATION / STEPS)
            finally:
                if release_on_finish:
                    actor.end_motion()

        self._traj_thread = threading.Thread(target=run, name="arm-traj", daemon=True)
        self._traj_thread.start()
        return DURATION

    def _solve_along_line(
        self,
        actor: "ArmActor",
        q_start: np.ndarray,
        pos_start: Any,
        pos_end: Any,
        rot: Any,
        step_m: float = 0.01,
    ) -> dict[str, Any]:

        START = np.asarray(pos_start, dtype=float)
        DELTA = np.asarray(pos_end, dtype=float) - START
        STEPS = max(1, int(math.ceil(float(np.linalg.norm(DELTA)) / step_m)))
        Q = np.asarray(q_start, dtype=float)
        for i in range(1, STEPS + 1):
            TARGET = START + DELTA * (i / STEPS)
            SOLVE = self._solve_to_pose(actor, TARGET, rot, gripper_mm=None, q_seed=Q)
            if not SOLVE.get("ok"):
                return SOLVE
            Q = SOLVE["_q_goal"].copy()
        return {"ok": True, "_q_goal": Q}#返回目标关节角度

    def _solve_to_pose(
        self,
        actor: "ArmActor",
        pos: Any,
        rot: Optional[Any],
        gripper_mm: Optional[float],
        max_iter: int = 200,#最大步数
        q_seed: Optional[np.ndarray] = None,#自定义起点
    ) -> dict[str, Any]:
        MODEL=LogicSystem.getInstance().get(EnvSimulateManager).actor.model
        IK_DATA = mujoco.MjData(MODEL)  # 本次 IK 的独立数据，不干扰渲染线程
        QPOS_ADR = actor.arm_qpos_adr
        DOF_ADR = actor.arm_dof_adr
        SITE_ID = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_SITE, "tcp")#要移动点的ID
        if SITE_ID < 0:
            raise RuntimeError("模型里找不到 tcp site")

        TARGET_POS = np.asarray(pos, dtype=float).reshape(-1)#强行拉伸成一维，reshape-1；
        if TARGET_POS.shape != (3,):
            raise ValueError(f"pos 需要 3 个分量，收到 {TARGET_POS.size} 个")

        Q0 = np.array(actor.get_arm_qpos(), dtype=float)
        TARGET_ROT = (
            mujoco_forward(Q0, MODEL, IK_DATA, QPOS_ADR, SITE_ID)[1]
            if rot is None
            else np.asarray(rot, dtype=float).reshape(3, 3)
        )

        # 多起点求解：从零位出发时机械臂完全伸直（奇异位形），单一起点容易解到
        # 肘部翻转 180° 的反向姿态，所以额外试几个初值，取最优解。
        # 初值的底座角先对准目标方位，避免目标在侧面/后面时迭代跑偏。
        AZ = math.atan2(float(TARGET_POS[1]), float(TARGET_POS[0]))
        SEEDS = [
            Q0,
            np.array([AZ, -0.5, 1.0, 0.0, 0.5, 0.0]),
            np.array([AZ, 0.5, -1.0, 0.0, 0.5, 0.0]),
            np.array([AZ, -1.0, 1.4, 0.0, 0.8, 0.0]),
        ]

        def solve_from(seed):
            return dls_ik(
                MODEL,
                IK_DATA,
                QPOS_ADR,
                DOF_ADR,
                SITE_ID,
                np.asarray(seed, dtype=float),
                TARGET_POS,
                TARGET_ROT,
                max_iter=max_iter,
                q_min=-JOINT_LIMIT_RAD,
                q_max=JOINT_LIMIT_RAD,
            )

        #对比种子得到最好的结果
        best = None
        if q_seed is not None:
            q_try, ok_try, it_try = solve_from(q_seed)
            if ok_try:
                err = float(np.linalg.norm(TARGET_POS - mujoco_forward(q_try, MODEL, IK_DATA, QPOS_ADR, SITE_ID)[0]))
                best = ((0, round(err, 6), float(np.linalg.norm(q_try))), q_try, ok_try, it_try)
        if best is None:
            for seed in SEEDS:
                q_try, ok_try, it_try = solve_from(seed)
                err = float(np.linalg.norm(TARGET_POS - mujoco_forward(q_try, MODEL, IK_DATA, QPOS_ADR, SITE_ID)[0]))
                # 先比是否收敛，再比位置误差，最后偏好关节角小的自然姿态
                score = (0 if ok_try else 1, round(err, 6), float(np.linalg.norm(q_try)))
                if best is None or score < best[0]:
                    best = (score, q_try, ok_try, it_try)
        _, q, ok, iters = best

        if ok and gripper_mm is not None:
            self.set_gripper(gripper_mm)  # 夹爪不参与轨迹，直接到位

        RESULT = {
            "ok": ok,
            "iters": iters,
            "q_deg": [round(math.degrees(v), 1) for v in q[:6]],#返回关节角度的度数
            "pos_err_m": float(np.linalg.norm(TARGET_POS - mujoco_forward(q, MODEL, IK_DATA, QPOS_ADR, SITE_ID)[0])),#返回位置误差
        }
        if ok:
            # 轨迹端点（内部键，move_to_pose 里弹出，不进 HTTP 响应）
            RESULT["_q_start"] = Q0.copy()
            RESULT["_q_goal"] = q[:6].copy()
        return RESULT

    # ---------- 其他（Cube / Loop / Replay） ----------
    def move_to_cube(self, gripper_mm: Optional[float] = None, record: bool = False) -> dict[str, Any]:
        APPROACH_OPEN = _C.IK_APPROACH_OPEN_MM
        HOVER_M = _C.IK_PREGRASP_HOVER_M
        LIFT_DELTA = _C.IK_GRASP_LIFT_M
        CLOSE_MM = gripper_mm if gripper_mm is not None else _C.IK_INITIAL_GRIPPER_MM#可以自主调节最小夹爪宽度

        CUBE_STATE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_state()
        POS = CUBE_STATE["pos"]  # cube 中心
        TCP_BELOW = _C.IK_GRASP_TCP_BELOW_M
        YAW = math.radians(CUBE_STATE["yaw_deg"])
        # 工具轴朝下 + 绕世界 Z 旋转 cube 的 yaw，让两指与 cube 侧面平行
        GRASP_ROT = np.array(
            [
                [math.cos(YAW), -math.sin(YAW), 0.0],
                [math.sin(YAW), math.cos(YAW), 0.0],
                [0.0, 0.0, 1.0],
            ]
        ) @ np.diag([1.0, -1.0, -1.0])
        GRASP_POS = [POS[0], POS[1], POS[2] - TCP_BELOW]
        RESULT: dict[str, Any] = {"ok": True, "stages": ["hover", "descend", "close", "lift"]}
        # 先验证抓取位姿可达，避免线程启动后才发现不可达（悬停位姿由它向上连续解出）
        if not self._solve_to_pose(self.actor, GRASP_POS, GRASP_ROT, gripper_mm=None).get("ok"):
            RESULT["ok"] = False
            RESULT["stage"] = "descend"
            RESULT["reason"] = f"抓取位姿不可达：{GRASP_POS}"
            return RESULT

        t = threading.Thread(
            target=self._grasp_run,
            args=(
                GRASP_POS,
                GRASP_ROT,
                APPROACH_OPEN,
                HOVER_M,
                LIFT_DELTA,
                CLOSE_MM,
                record,
                RESULT,
            ),
            name="arm-grasp",
            daemon=True,
        )
        t.start()
        return RESULT

    def _grasp_run(
        self,
        pos: list[float],
        grasp_rot: np.ndarray,
        approach_open_mm: float,
        hover_m: float,
        lift_delta_m: float,
        close_mm: float,
        record: bool,
        result: dict[str, Any],
    ) -> None:
        """四段抓取流水线的后台实现；共用一次 begin/end_motion。"""
        ACTOR = self.actor
        if not ACTOR.begin_motion():
            result.update(ok=False, reason="已有运动在执行")
            return

        MONITOR: Optional[MonitorSimulateManager] = None
        RECORD_ID: Optional[str] = None
        if record:
            MONITOR = LogicSystem.getInstance().get(MonitorSimulateManager)
            CUBE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_by_id(0)
            RECORD_ID = MONITOR.start_recording(
                {"kind": "grasp", "stages": list(result.get("stages", []))},
                ACTOR,
                CUBE,
            )

        try:
            GRASP_POS = list(pos)
            HOVER_POS = [GRASP_POS[0], GRASP_POS[1], GRASP_POS[2] + hover_m]

            # 先解抓取位姿（多起点保证可达），再由它向上连续解出悬停位姿：
            # 两段处在同一构型分支上，下降才不会中途翻肘横向扫过去撞跑方块
            SOLVE_GRASP = self._solve_to_pose(ACTOR, GRASP_POS, grasp_rot, gripper_mm=None)
            if not SOLVE_GRASP.get("ok"):
                result.update(ok=False, stage="descend", reason=SOLVE_GRASP.get("reason", "IK 失败"))
                return
            Q_GRASP = SOLVE_GRASP["_q_goal"].copy()
            SOLVE_HOVER = self._solve_along_line(ACTOR, Q_GRASP, GRASP_POS, HOVER_POS, grasp_rot)
            if not SOLVE_HOVER.get("ok"):
                result.update(ok=False, stage="hover", reason=SOLVE_HOVER.get("reason", "IK 失败"))
                return
            Q_HOVER = SOLVE_HOVER["_q_goal"].copy()

            # -------- stage 1: hover（张开夹爪移动到 cube 正上方） --------
            ACTOR.set_gripper_mm(approach_open_mm)
            Q_NOW = np.array(ACTOR.get_arm_qpos(), dtype=float)
            DUR = self._start_trajectory(ACTOR, Q_NOW, Q_HOVER, release_on_finish=False)
            time.sleep(DUR + 0.2)

            # -------- stage 2: descend（垂直下降到抓取位姿） --------
            Q_NOW = np.array(ACTOR.get_arm_qpos(), dtype=float)
            DUR = self._start_trajectory(
                ACTOR, Q_NOW, Q_GRASP, release_on_finish=False
            )
            time.sleep(DUR + 0.2)

            # -------- stage 3: close（两指夹紧，靠摩擦真实抓取） --------
            ACTOR.set_gripper_mm(close_mm)
            time.sleep(0.4)

            # -------- stage 4: lift（抬升；IK 失败则复用已验证可达的 hover 解） --------
            LIFT_POS = [GRASP_POS[0], GRASP_POS[1], GRASP_POS[2] + lift_delta_m]
            SOLVE_LIFT = self._solve_along_line(
                ACTOR, Q_GRASP, GRASP_POS, LIFT_POS, grasp_rot
            )
            Q_LIFT = SOLVE_LIFT["_q_goal"].copy() if SOLVE_LIFT.get("ok") else Q_HOVER
            Q_NOW = np.array(ACTOR.get_arm_qpos(), dtype=float)
            DUR = self._start_trajectory(ACTOR, Q_NOW, Q_LIFT, release_on_finish=False)
            time.sleep(DUR + 0.2)

            result["ok"] = True
            result["final_pos"] = LIFT_POS
        except Exception as e:
            result.update(ok=False, reason=str(e))
        finally:
            if MONITOR is not None:
                MONITOR.stop_recording(
                    RECORD_ID,
                    "completed" if result.get("ok") else "failed",
                    {"ok": result.get("ok"), "reason": result.get("reason", "")},
                )
            ACTOR.end_motion()

    def start_loop(self, count: int = 10, record: bool = False) -> dict[str, Any]:
        """循环 N 次：随机 cube → 抓取；record=True 时每轮都落一条 monitor 记录。"""
        if getattr(self, "_loop_thread", None) and self._loop_thread.is_alive():
            return {"ok": False, "reason": "循环已在执行"}
        self._loop_stop_evt = threading.Event()
        self._loop_countdown = count
        self._loop_thread = threading.Thread(
            target=self._loop_run, args=(count, record), name="arm-loop", daemon=True
        )
        self._loop_thread.start()
        return {"ok": True, "count": count, "recording": record}

    def stop_loop(self) -> dict[str, Any]:
        if getattr(self, "_loop_stop_evt", None) is not None:
            self._loop_stop_evt.set()
        return {"ok": True, "loop": False}

    def replay_record(self, record_id: str) -> dict[str, Any]:
        """按记录的关节轨迹回放（后台线程执行，立即返回帧数与时长）。"""
        MONITOR = LogicSystem.getInstance().get(MonitorSimulateManager)
        try:
            RECORD = MONITOR.get_record(record_id)
        except KeyError:
            return {"ok": False, "reason": f"记录 {record_id} 不存在"}
        FRAMES = RECORD.get("frames") or []
        if not FRAMES:
            return {"ok": False, "reason": "记录没有帧数据"}
        if not self.actor.begin_motion():
            return {"ok": False, "reason": "已有运动在执行"}

        STEPS = len(FRAMES)
        DURATION = round((STEPS - 1) / 30.0, 2)

        CUBE = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_by_id(0)

        def run() -> None:
            ACTOR = self.actor
            try:
                for FRAME in FRAMES:
                    if self._task_stop_event.is_set():
                        return
                    ANGLES = FRAME.get("angles_deg") or []
                    if len(ANGLES) == 6:
                        ACTOR.set_angles(*ANGLES, _from_ik=True)
                    ACTOR.set_gripper_mm(float(FRAME.get("gripper_mm", 0.0)))
                    CUBE_POS = FRAME.get("cube_pos")
                    if CUBE is not None and CUBE_POS:
                        CUBE.set_pose(list(CUBE_POS))
                        CUBE_ROT = FRAME.get("cube_rot")
                        if CUBE_ROT:
                            CUBE.set_rotation(list(CUBE_ROT))
                        CUBE.apply_to_sim()  # 位置每帧都变，会同时清零速度
                    time.sleep(1.0 / 30.0)
            finally:
                ACTOR.end_motion()

        threading.Thread(target=run, name="arm-replay", daemon=True).start()
        return {"ok": True, "steps": STEPS, "duration_s": DURATION}

    def _loop_run(self, count: int, record: bool) -> None:
        """循环体：randomize_cube → move_to_cube。"""
        stop_evt = self._loop_stop_evt
        for i in range(count):
            if stop_evt.is_set():
                break
            LogicSystem.getInstance().get(CubeSimulateManager).randomize_cube()
            self.move_to_cube(record=record)
            wait_start = 5.0
            while not self.actor.motion_busy and wait_start > 0:
                if stop_evt.is_set():
                    return
                time.sleep(0.05)
                wait_start -= 0.05
            timeout = 60
            while self.actor.motion_busy and timeout > 0:
                if stop_evt.is_set():
                    return
                time.sleep(0.2)
                timeout -= 0.2
