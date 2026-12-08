"""视觉搜索：腕部相机逐构型扫描，用几何投影判断方块是否在视野内。

不依赖大模型，也不看像素：把方块中心投影到 wrist_cam 的相机坐标系，
按 fovy 与画面宽高比做视锥裁剪（并把方块半径算进去，允许边缘露出一部分），
判断是否落在第一人称画面内，同时给出水平分区。
找到后仍靠关节角记住位置——位置靠关节角记住，不靠图像记忆。
"""

from __future__ import annotations

import math
import threading
from typing import TYPE_CHECKING, Any

from function.LogicSystem import LogicSystem
from simulate.config import HEIGHT, WIDTH

if TYPE_CHECKING:
    from simulate.arm_simulate.arm_manager import ArmSimulateManager

# 扫描构型：6 个关节角度（度），腕部相机朝向不同方向。
# 腕部相机 fovy=59°（水平约 74°），右侧约四分之一画面被夹爪支架遮挡，
# 有效视野再减约 18°，因此底座每 45° 一档，横向覆盖整圈 360° 且相邻仍有重叠。
# 每档两种俯仰：近景俯视（俯角约 68°）覆盖近处地面与坑底，
# 远景斜视（俯角约 30°）覆盖台阶与外圈。
# 最后一个构型是初始观察位：腕部朝下看正前方，作为抓取前确认位。
SCAN_POSES: list[list[float]] = [
    # 近景俯视，底座绕一圈
    [-157.5, -40.0, -40.0, 0.0, 20.0, 0.0],
    [-112.5, -40.0, -40.0, 0.0, 20.0, 0.0],
    [-67.5, -40.0, -40.0, 0.0, 20.0, 0.0],
    [-22.5, -40.0, -40.0, 0.0, 20.0, 0.0],
    [22.5, -40.0, -40.0, 0.0, 20.0, 0.0],
    [67.5, -40.0, -40.0, 0.0, 20.0, 0.0],
    [112.5, -40.0, -40.0, 0.0, 20.0, 0.0],
    [157.5, -40.0, -40.0, 0.0, 20.0, 0.0],
    # 远景斜视，底座绕一圈
    [-157.5, -40.0, -60.0, 0.0, 60.0, 0.0],
    [-112.5, -40.0, -60.0, 0.0, 60.0, 0.0],
    [-67.5, -40.0, -60.0, 0.0, 60.0, 0.0],
    [-22.5, -40.0, -60.0, 0.0, 60.0, 0.0],
    [22.5, -40.0, -60.0, 0.0, 60.0, 0.0],
    [67.5, -40.0, -60.0, 0.0, 60.0, 0.0],
    [112.5, -40.0, -60.0, 0.0, 60.0, 0.0],
    [157.5, -40.0, -60.0, 0.0, 60.0, 0.0],
    # 初始观察位
    [0.0, -20.0, -60.0, 0.0, 20.0, 0.0],
]

# 腕部画面里被夹爪支架挡住的区域（归一化图像坐标，左上角 (0,0)，右下角 (1,1)）。
# 实测遮挡带从 x≈490/640 开始，取 0.74 留一点余量；整条右侧带一律视为被挡。
# 若某个构型下方仍有可见区域，可把多边形下边界调小，或再加一个多边形。
OCCLUDED_POLYGONS: list[list[tuple[float, float]]] = [
    [(0.74, 0.0), (1.0, 0.0), (1.0, 1.0), (0.74, 1.0)],
]

SCAN_SETTLE_S: float = 0.2  # 轨迹结束后多等一会儿，让仿真把相机位姿更新到位
WRIST_CAM: str = "wrist_cam"
ZONE_EDGE: float = 0.33  # 归一化水平坐标的分区边界


def scan_for_cube(stop_event: threading.Event) -> dict[str, Any]:
    """依次转到每个扫描构型，做一次视锥判断，找到即返回。"""
    ARM = _arm()
    try:
        for INDEX, POSE in enumerate(SCAN_POSES):
            if stop_event.is_set():
                return _cancelled(INDEX)

            MOVED = ARM.move_to_joints(POSE)
            if not MOVED.get("ok"):
                return {"ok": False, "found": False, "scanned": INDEX, "reason": MOVED.get("reason", "关节移动失败")}
            if stop_event.wait(MOVED["duration_s"] + SCAN_SETTLE_S):
                ARM.cancel_trajectory()  # 打断在途轨迹，避免停止后还在转
                return _cancelled(INDEX)

            VERDICT = _wrist_verdict()
            if not VERDICT["visible"]:
                continue

            return {
                "ok": True,
                "found": True,
                "index": INDEX,
                "qpos": _current_qpos_deg(ARM.actor),
                "zone": VERDICT["zone"],
                "scanned": INDEX + 1,
            }
        return {"ok": True, "found": False, "scanned": len(SCAN_POSES)}
    finally:
        ARM.cancel_trajectory()  # 异常/提前返回时别留下还在转的轨迹


def _wrist_verdict() -> dict[str, Any]:
    """把方块中心投到腕部相机坐标系，判断是否在画面内以及大致在哪一侧。"""
    import mujoco

    from simulate.cube_simulate.cube_simulate_manager import CubeSimulateManager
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


def _occluded(norm_x: float, norm_y: float) -> bool:
    """归一化画面坐标 (x 右正、y 上正) 是否落在被夹爪支架遮挡的区域内。"""
    U = (norm_x + 1.0) / 2.0
    V = (1.0 - norm_y) / 2.0  # 图像坐标 y 向下
    return any(_inside_polygon(U, V, POLYGON) for POLYGON in OCCLUDED_POLYGONS)


def _inside_polygon(u: float, v: float, polygon: list[tuple[float, float]]) -> bool:
    """射线法判断点是否在多边形内。"""
    INSIDE = False
    J = len(polygon) - 1
    for I in range(len(polygon)):
        UI, VI = polygon[I]
        UJ, VJ = polygon[J]
        if (VI > v) != (VJ > v) and u < (UJ - UI) * (v - VI) / (VJ - VI) + UI:
            INSIDE = not INSIDE
        J = I
    return INSIDE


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


def _arm() -> ArmSimulateManager:
    """机械臂业务管理器由 LogicSystem 统一持有，这里按需取，不靠传参。"""
    from simulate.arm_simulate.arm_manager import ArmSimulateManager

    return LogicSystem.getInstance().get(ArmSimulateManager)


def _current_qpos_deg(actor: Any) -> list[float]:
    """当前 6 关节角，统一换成度。"""
    return [round(math.degrees(v), 1) for v in actor.get_arm_qpos()]


def _cancelled(scanned: int) -> dict[str, Any]:
    return {
        "ok": False,
        "found": False,
        "cancelled": True,
        "scanned": scanned,
        "reason": "扫描被取消",
    }
