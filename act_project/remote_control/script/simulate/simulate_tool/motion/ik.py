"""6D DLS 逆运动学（阻尼最小二乘法）。

MuJoCo DLS 逆运动学，输入：
    model / ik_data —— MuJoCo 模型与本次 IK 的独立数据
    qpos_adr / dof_adr —— 机械臂的位置、速度自由度索引
    site_id   —— 末端执行器 site ID
    q0        —— 初始猜测 [nq]
    target_pos [3]
    target_rot [3,3]
    lam       —— DLS 阻尼（越大越稳但越慢）
    max_iter  —— 最大迭代
    pos_tol   —— 位置收敛阈值（米）
    rot_tol   —— 姿态收敛阈值（弧度，等价旋转向量长度）

返回：
    (q_final, success, iters)
"""

import numpy as np
from typing import Any, Optional


def mujoco_forward(
    q: np.ndarray,
    model: Any,
    ik_data: Any,
    qpos_adr: Any,
    site_id: int,
) -> tuple[np.ndarray, np.ndarray]:
    """通过 MuJoCo 正运动学将关节角转换为末端位姿。

    参数：
        q: 机械臂各关节角，单位为弧度，长度应与 qpos_adr 一致。
        model: MuJoCo 模型对象 MjModel，保存关节、刚体和 site 等模型结构。
        ik_data: 本次 IK 使用的 MuJoCo MjData，用于写入关节角并计算状态。
        qpos_adr: 机械臂各关节在 ik_data.qpos 中的位置索引。
        site_id: 末端执行器 site（当前为 tcp）在模型中的 ID。

    返回：
        (position, rotation)：末端三维坐标和 3×3 旋转矩阵。
    """
    import mujoco

    ik_data.qpos[qpos_adr] = q
    mujoco.mj_forward(model, ik_data)
    return (
        ik_data.site_xpos[site_id].copy(),
        ik_data.site_xmat[site_id].reshape(3, 3).copy(),
    )


def mujoco_jacobian(
    q: np.ndarray,
    model: Any,
    ik_data: Any,
    qpos_adr: Any,
    dof_adr: Any,
    site_id: int,
) -> np.ndarray:
    """计算机械臂末端的 6×n 雅可比矩阵。

    参数：
        q: 计算雅可比时采用的机械臂关节角，单位为弧度。
        model: MuJoCo 模型对象 MjModel；model.nv 是模型的速度自由度总数。
        ik_data: 本次 IK 使用的 MuJoCo MjData，用于保存 q 对应的模型状态。
        qpos_adr: 机械臂各关节在 ik_data.qpos 中的位置索引，用于写入 q。
        dof_adr: 机械臂关节对应的速度自由度索引，用于从整个模型的雅可比中选列。
        site_id: 要计算雅可比的末端执行器 site ID。

    返回：
        6×n 雅可比矩阵；前三行描述末端 XYZ 位置变化，后三行描述旋转变化，
        n 是机械臂参与 IK 的关节自由度数。
    """
    import mujoco

    ik_data.qpos[qpos_adr] = q
    mujoco.mj_forward(model, ik_data)
    jacp = np.zeros((3, model.nv))
    jacr = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, ik_data, jacp, jacr, site_id)
    return np.vstack([jacp, jacr])[:, dof_adr]


def rpy_to_matrix(rpy_rad: Any) -> np.ndarray:
    """固定轴 Roll/Pitch/Yaw（弧度）转旋转矩阵，顺序为 Rz @ Ry @ Rx。"""
    roll, pitch, yaw = np.asarray(rpy_rad, dtype=float).reshape(3)
    cr, sr = np.cos(roll), np.sin(roll)
    cp, sp = np.cos(pitch), np.sin(pitch)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def matrix_to_rpy(rot: Any) -> np.ndarray:
    """旋转矩阵转固定轴 Roll/Pitch/Yaw（弧度）。"""
    rot = np.asarray(rot, dtype=float).reshape(3, 3)
    return np.array([
        np.arctan2(rot[2, 1], rot[2, 2]),
        np.arctan2(-rot[2, 0], np.hypot(rot[0, 0], rot[1, 0])),
        np.arctan2(rot[1, 0], rot[0, 0]),
    ])


def dls_ik(
    model: Any,
    ik_data: Any,
    qpos_adr: Any,
    dof_adr: Any,
    site_id: int,
    q0: Any,
    target_pos: Any,
    target_rot: Any,
    lam: float = 0.05,
    max_iter: int = 400,
    pos_tol: float = 2e-3,
    rot_tol: float = 4e-2,
    q_min: Optional[Any] = None,
    q_max: Optional[Any] = None,
) -> tuple[np.ndarray, bool, int]:
    """使用 MuJoCo 正运动学和雅可比求解 6D 阻尼最小二乘 IK。

    参数：
        model: MuJoCo 模型对象 MjModel。
        ik_data: 本次求解专用的 MuJoCo MjData，不应与渲染线程共用。
        qpos_adr: 机械臂关节在 ik_data.qpos 中的位置索引。
        dof_adr: 机械臂关节在模型速度自由度中的索引，用于截取雅可比列。
        site_id: 作为 IK 末端执行器的 site ID。
        q0: IK 的初始关节角猜测，单位为弧度。
        target_pos: 目标末端 XYZ 坐标，单位为米，形状为 (3,)。
        target_rot: 目标末端姿态，形状为 3×3 的旋转矩阵。
        lam: DLS 阻尼系数；越大越稳定，但收敛通常越慢。
        max_iter: 最大迭代次数。
        pos_tol: 位置收敛阈值，单位为米。
        rot_tol: 姿态收敛阈值，单位为弧度。
        q_min: 每个关节允许的最小角度，单位为弧度；None 表示不限制。
        q_max: 每个关节允许的最大角度，单位为弧度；None 表示不限制。

    返回：
        (q, success, iterations)：最终关节角（弧度）、是否收敛、实际迭代次数。
    """
    q = np.array(q0, dtype=float)
    ep = np.asarray(target_pos, dtype=float)

    for it in range(max_iter):
        pos, rot = mujoco_forward(q, model, ik_data, qpos_adr, site_id)
        err_p = ep - pos
        err_r = 0.5 * (
            np.cross(rot[:, 0], target_rot[:, 0])
            + np.cross(rot[:, 1], target_rot[:, 1])
            + np.cross(rot[:, 2], target_rot[:, 2])
        )
        if np.linalg.norm(err_p) < pos_tol and np.linalg.norm(err_r) < rot_tol:
            return q, True, it

        J = mujoco_jacobian(
            q,
            model,
            ik_data,
            qpos_adr,
            dof_adr,
            site_id,
        )  # (6, nq)
        e = np.concatenate([err_p, err_r])  # (6,)
        dq = J.T @ np.linalg.solve(J @ J.T + lam**2 * np.eye(6), e)#即雅可比矩阵的伪逆
        q = q + dq
        if q_min is not None:
            q = np.maximum(q, q_min)
        if q_max is not None:
            q = np.minimum(q, q_max)

    return q, False, max_iter

