"""GraspActor：夹取实体的状态载体。

只持有夹取目标位姿（tcp）与夹爪开口、悬停/抬升高度等物理参数，
并提供由这些参数直接推导的几何量（悬停位、抬升位）。
不含阶段推进、可达判定、抓取成功判定等业务逻辑——那属于 GraspSimulateManager。
"""

import numpy as np

from simulate.config import (
    IK_APPROACH_OPEN_MM,
    IK_GRASP_LIFT_M,
    IK_GRASP_TCP_BELOW_M,
    IK_INITIAL_GRIPPER_MM,
    IK_PREGRASP_HOVER_M,
)


class GraspActor:
    """夹取位姿与夹爪参数的载体（不含业务编排）。"""

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._grasp_pos: list[float] = [0.0, 0.0, 0.0]  # tcp 抓取位置，世界坐标（米）
        self._grasp_rot: np.ndarray = np.diag([1.0, -1.0, -1.0])  # tcp 抓取姿态：工具轴朝下
        self._tcp_below_m: float = IK_GRASP_TCP_BELOW_M  # 抓取时 tcp 低于 cube 中心的距离（米）
        self._approach_open_mm: float = IK_APPROACH_OPEN_MM  # 悬停/下降段的夹爪开口（毫米）
        self._hover_m: float = IK_PREGRASP_HOVER_M  # 抓取前悬停在 cube 正上方的高度（米）
        self._lift_m: float = IK_GRASP_LIFT_M  # 抓取后沿世界 Z 抬升的高度（米）
        self._close_mm: float = IK_INITIAL_GRIPPER_MM  # 夹紧时的夹爪开口（毫米）

    # ---------- Set ----------
    def set_grasp_pose(self, pos: list[float], rot: np.ndarray) -> None:
        """设置 tcp 抓取位姿：pos 世界坐标（米），rot 3x3 旋转矩阵。"""
        self._grasp_pos = [float(v) for v in pos]
        self._grasp_rot = np.asarray(rot, dtype=float).reshape(3, 3).copy()

    def set_tcp_below_m(self, m: float) -> None:
        self._tcp_below_m = float(m)

    def set_approach_open_mm(self, mm: float) -> None:
        self._approach_open_mm = float(mm)

    def set_hover_m(self, m: float) -> None:
        self._hover_m = float(m)

    def set_lift_m(self, m: float) -> None:
        self._lift_m = float(m)

    def set_close_mm(self, mm: float) -> None:
        self._close_mm = float(mm)

    # ---------- Get ----------
    @property
    def grasp_pos(self) -> list[float]:
        return list(self._grasp_pos)

    @property
    def grasp_rot(self) -> np.ndarray:
        return self._grasp_rot.copy()

    @property
    def tcp_below_m(self) -> float:
        return self._tcp_below_m

    @property
    def approach_open_mm(self) -> float:
        return self._approach_open_mm

    @property
    def hover_m(self) -> float:
        return self._hover_m

    @property
    def lift_m(self) -> float:
        return self._lift_m

    @property
    def close_mm(self) -> float:
        return self._close_mm

    def get_hover_pos(self) -> list[float]:
        """抓取位姿正上方 hover_m 处的 tcp 位置。"""
        X, Y, Z = self._grasp_pos
        return [X, Y, Z + self._hover_m]

    def get_lift_pos(self) -> list[float]:
        """抓取位姿正上方 lift_m 处的 tcp 位置。"""
        X, Y, Z = self._grasp_pos
        return [X, Y, Z + self._lift_m]
