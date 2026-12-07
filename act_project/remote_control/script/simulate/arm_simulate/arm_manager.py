"""ArmSimulateManager：myCobot 280 Pi 仿真业务入口。

职责：创建并持有 ArmActor，对外提供机械臂运动与 IK 接口。
机械臂的全部状态都在 ArmActor 里，本类只做业务编排。
抓取流水线（hover → descend → close → lift）不在这里，由 GraspSimulateManager 负责。
"""

import math
import os
import sys
import threading
from typing import Any, Optional

import mujoco
import numpy as np

# 把 script/ 加进 sys.path，这样 simulate/ 和 function/ 都可见
_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from function.LogicSystem import BaseService, LogicSystem
from function.TaskHandle import TaskHandle
from function.TaskSystem import TaskSystem

from simulate.arm_simulate.arm_actor import JOINT_LIMIT_RAD, ArmActor
from simulate.arm_simulate.motion.ik import dls_ik, mujoco_forward
from simulate.env_simulate.env_simulate_manager import EnvSimulateManager


class ArmSimulateManager(BaseService):
    """myCobot 280 Pi 仿真业务管理器（由 LogicSystem 驱动生命周期）。"""

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._actor: Optional[ArmActor] = None
        self._running: bool = False

    def init(self, *args: Any, **kwargs: Any) -> None:
        self.start()

    def unload(self) -> None:
        self.stop()

    def start(self) -> None:
        if self._running:
            return
        self.actor
        self._running = True

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        self.cancel_trajectory()
        self.actor.reset()
        print("[ArmSimulate] 已停止")

    # ---------- Set ----------
    def set_angles(self, *angles_deg: float) -> None:
        self.actor.set_angles(*angles_deg)

    def set_motion_angles(self, *angles_deg: float) -> None:
        """在已取得运动控制权的流程中更新关节目标角。"""
        self.actor.set_angles(*angles_deg, _from_ik=True)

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

    def get_tcp_pose(self) -> dict[str, Any]:
        """当前 tcp 位姿：pos=[x,y,z] 米，rot=3x3 世界旋转矩阵（正运动学）。"""
        ACTOR = self.actor
        MODEL = LogicSystem.getInstance().get(EnvSimulateManager).actor.model
        SITE_ID = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_SITE, "tcp")
        if SITE_ID < 0:
            raise RuntimeError("模型里找不到 tcp site")
        DATA = mujoco.MjData(MODEL)
        POS, ROT = mujoco_forward(
            np.asarray(ACTOR.get_arm_qpos(), dtype=float),
            MODEL,
            DATA,
            ACTOR.arm_qpos_adr,
            SITE_ID,
        )
        return {"pos": [float(v) for v in POS], "rot": ROT}

    # ---------- 其他 ----------
    def begin_motion(self) -> bool:
        return self.actor.begin_motion()

    def end_motion(self) -> None:
        self.actor.end_motion()

    def reset(self) -> None:
        self.set_angles(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        self.set_gripper(0.0)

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
            RESULT = self.solve_to_pose(ACTOR, pos, rot, gripper_mm, max_iter)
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
        RESULT["duration_s"] = self.start_trajectory(ACTOR, Q_START, Q_GOAL)
        return RESULT

    def move_to_joints(self, angles_deg: Any, release_on_finish: bool = True) -> dict[str, Any]:
        """关节空间移动：从当前关节角平滑插值到目标角（度），异步执行。

        与 move_to_pose 一致：立即返回 duration_s，运动权由轨迹线程在结束时释放。
        """
        ANGLES = list(angles_deg)
        if len(ANGLES) != 6:
            raise ValueError(f"需要 6 个关节角，收到 {len(ANGLES)} 个")
        ACTOR = self.actor
        if not ACTOR.begin_motion():
            return {
                "ok": False,
                "busy": True,
                "reason": "已有运动在执行，禁止并发 IK / 手动控制",
            }
        Q_START = np.array(ACTOR.get_arm_qpos(), dtype=float)
        Q_GOAL = np.array([math.radians(v) for v in ANGLES], dtype=float)
        try:
            DURATION = self.start_trajectory(ACTOR, Q_START, Q_GOAL, release_on_finish=release_on_finish)
        except Exception:
            ACTOR.end_motion()
            raise
        return {
            "ok": True,
            "q_deg": [round(math.degrees(v), 1) for v in Q_GOAL],
            "duration_s": DURATION,
        }

    def start_trajectory(
        self,
        actor: "ArmActor",
        q_start: np.ndarray,
        q_goal: np.ndarray,
        release_on_finish: bool = True,
    ) -> float:
        DELTA = np.abs(q_goal - q_start)
        DURATION = min(6.0, max(0.8, float(DELTA.max()) / math.radians(60)))

        STOP_EVENT = threading.Event()

        def run() -> None:
            try:
                STEPS = max(1, int(DURATION * 30))#30HZ，乘积得出一共要进行几次运算
                for i in range(1, STEPS + 1):
                    if STOP_EVENT.is_set():
                        return
                    t = i / STEPS
                    s = t * t * (3 - 2 * t)  # smoothstep，起止无冲击
                    q = q_start + (q_goal - q_start) * s#插值！！
                    actor.set_angles(*[math.degrees(v) for v in q], _from_ik=True)
                    if STOP_EVENT.wait(DURATION / STEPS):
                        return
            finally:
                if release_on_finish:
                    actor.end_motion()

        self.cancel_trajectory()
        HANDLE = TaskHandle("arm-traj", run, STOP_EVENT)
        TaskSystem.getInstance().submit(HANDLE)
        return DURATION

    def cancel_trajectory(self) -> None:
        TaskSystem.getInstance().stop_task("arm-traj", timeout_s=1.0)#确保退出防止出现新的任务

    def solve_along_line(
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
            SOLVE = self.solve_to_pose(actor, TARGET, rot, gripper_mm=None, q_seed=Q)
            if not SOLVE.get("ok"):
                return SOLVE
            Q = SOLVE["_q_goal"].copy()
        return {"ok": True, "_q_goal": Q}#返回目标关节角度

    def solve_to_pose(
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
