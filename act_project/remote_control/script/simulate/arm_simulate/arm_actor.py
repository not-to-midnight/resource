"""ArmActor：机械臂实体。

集中持有机械臂的可变状态——关节目标、夹爪开度、最新渲染帧。
仿真模型归 EnvActor 所有，本类只持有其引用（由 EnvSimulateManager 注入），
不做模型构建与物理步进。
"""

import math
import threading
from typing import Any, Optional

from simulate.config import (
    ARM_INITIAL_ANGLES_DEG,
    ARM_INITIAL_GRIPPER_MM,
    WRIST_CAM_FOVY_DEG,
    WRIST_CAM_POS,
)
from simulate.env_simulate.env_actor import EnvActor

JOINT_LIMIT_RAD = 2.9  # 关节角限幅（弧度）
GRIPPER_MAX_M = 0.040  # 夹爪最大开口（米）：两指内侧间距；单指行程 20mm，物理上限 42mm
FINGER_MIN_GAP_M = 0.002  # 两指完全并拢时的内侧间隙（与 MJCF 指块几何一致）
FINGER_MAX_TRAVEL_M = 0.020  # 单指最大行程（与 MJCF grip_l/grip_r 的 joint range 一致）
CAMERAS = ("main", "wrist", "chase")


class ArmActor:
    """myCobot 280 Pi 的状态载体（不含渲染，不含业务编排）。"""

    JOINT_COUNT = 6  # 臂关节数量（前 6 个执行器）

    # ---------- 生命周期 ----------
    def __init__(self) -> None:

        self._targets: list[float] = [math.radians(v) for v in ARM_INITIAL_ANGLES_DEG]  # 关节目标角，弧度
        self._gripper: float = ARM_INITIAL_GRIPPER_MM / 1000.0  # 夹爪开度，米；0 = 闭合

        self._frames: dict[str, bytes] = {name: b"" for name in CAMERAS}  # 转换为二进制字节流
        self._env: Optional[EnvActor] = None  # 由 EnvSimulateManager 注入
        self.arm_qpos_adr: list[int] = list(range(6))
        self.arm_dof_adr: list[int] = list(range(6))

        self._wrist_cam_pos: list[float] = list(WRIST_CAM_POS)  # 腕部相机局部偏移（米）
        self._wrist_cam_fovy: float = WRIST_CAM_FOVY_DEG  # 腕部相机垂直视场角（度）

        self._frame_lock: threading.Lock = threading.Lock()  # 保护渲染帧
        self._ctrl_lock: threading.Lock = threading.Lock()  # 保护关节目标 / 夹爪开度
        self._motion_lock: threading.Lock = threading.Lock()
        self._cam_lock: threading.Lock = threading.Lock()  # 保护腕部相机参数

        self.set_env()
    # ---------- Set ----------
    def set_env(self) -> None:
        """接收 EnvSimulateManager 分发来的环境实体。"""
        from simulate.env_simulate.env_simulate_manager import EnvSimulateManager
        from function.LogicSystem import LogicSystem
        ENV=LogicSystem.getInstance().get(EnvSimulateManager).actor
        self._env = ENV
        self.arm_qpos_adr = list(ENV.arm_qpos_adr)
        self.arm_dof_adr = list(ENV.arm_dof_adr)

    def set_angles(self, *angles_deg: float, _from_ik: bool = False) -> None:
        if not _from_ik and self._motion_lock.locked():
            raise RuntimeError("IK 正在解算，已禁止手动控制")
        if len(angles_deg) != 6:
            raise ValueError(f"需要 6 个关节角，收到 {len(angles_deg)} 个")
        RADS = [
            max(-JOINT_LIMIT_RAD, min(JOINT_LIMIT_RAD, math.radians(d)))
            for d in angles_deg
        ]
        with self._ctrl_lock:
            self._targets[:] = RADS

    def set_gripper_mm(self, mm: float) -> None:
        with self._ctrl_lock:
            self._gripper = max(0.0, min(GRIPPER_MAX_M, mm / 1000.0))

    def set_frames(self, main: bytes, wrist: bytes, chase: bytes) -> None:
        with self._frame_lock:
            self._frames["main"] = main
            self._frames["wrist"] = wrist
            self._frames["chase"] = chase

    def set_wrist_cam(self, pos: Any, fovy: Optional[float] = None) -> None:
        """设置腕部相机参数：pos=[x,y,z] 米（夹爪局部系），fovy 度。"""
        with self._cam_lock:
            self._wrist_cam_pos = [float(p) for p in pos]
            if fovy is not None:
                self._wrist_cam_fovy = float(fovy)

    # ---------- Get ----------
    @property
    def motion_busy(self) -> bool:
        return self._motion_lock.locked()

    def get_state(self) -> dict[str, Any]:
        """获取当前控制目标状态。"""
        with self._ctrl_lock:
            TARGETS = list(self._targets)
            GRIP = self._gripper
        return {
            "angles_deg": [round(math.degrees(a), 1) for a in TARGETS],
            "angles_rad": TARGETS,
            "gripper_m": GRIP,
            "gripper_mm": round(GRIP * 1000.0, 1),
            "motion_busy": self.motion_busy,
        }

    def get_arm_qpos(self) -> list[float]:
        """获取机械臂在仿真中的实际关节位置，输出是每一个关节的角度。"""
        if self._env is None:
            return []
        with self._env.sim_lock:
            DATA = self._env.data
            return [float(DATA.qpos[a]) for a in self.arm_qpos_adr]

    def get_frame(self, name: str = "main") -> bytes:
        name = name.lower()
        with self._frame_lock:
            return self._frames[name]

    def get_wrist_cam(self) -> tuple[list[float], float]:
        """获取腕部相机参数：(pos=[x,y,z] 米（夹爪局部系）, fovy 度)。"""
        with self._cam_lock:
            return list(self._wrist_cam_pos), self._wrist_cam_fovy

    # ---------- 其他 ----------
    def reset(self) -> None:
        with self._ctrl_lock:
            self._targets[:] = [math.radians(v) for v in ARM_INITIAL_ANGLES_DEG]
            self._gripper = ARM_INITIAL_GRIPPER_MM / 1000.0

    def apply_to_sim(self) -> None:
        """把当前关节目标角与夹爪开度写进仿真 ctrl。"""
        env = self._env
        if env is None:
            return
        with self._ctrl_lock:
            TARGETS = list(self._targets)
            GRIP = self._gripper
        FINGER = max(0.0, min(FINGER_MAX_TRAVEL_M, (GRIP - FINGER_MIN_GAP_M) / 2.0))
        with env.sim_lock:
            DATA = env.data
            if DATA is not None:
                DATA.ctrl[:6] = TARGETS
                DATA.ctrl[6:] = FINGER

    def begin_motion(self) -> bool:
        """申请运动控制权（IK 与手动互斥）。"""
        return self._motion_lock.acquire(blocking=False)

    def end_motion(self) -> None:
        if self._motion_lock.locked():
            self._motion_lock.release()
