from dataclasses import dataclass
from typing import Optional

import mujoco

from simulate.config import CUBE_INITIAL_POS
from simulate.env_simulate.env_actor import EnvActor


@dataclass
class CubeData:
    id: int
    pos: list[float]
    rot: Optional[list[float]] = None
    size_mm: float = 24.0
    grasped: bool = False


class CubeActor:
    """方块智能体。字段规范：

    id      : 非空字符串，唯一标识一个方块智能体
    """

    BODY_NAME = "cube"  # 方块在 MJCF worldbody 中的 body 名

    # ---------- 生命周期 ----------
    def __init__(self, config: CubeData) -> None:
        self.data: CubeData = config
        self._env: Optional[EnvActor] = None  # 由 CubeSimulateManager 注入的仿真环境实体
        self._qpos_adr: Optional[int] = None  # 方块 freejoint 在 qpos 中的起始索引
        self._dof_adr: Optional[int] = None  # 方块 freejoint 在 qvel 中的起始索引
        self._geom_id: Optional[int] = None  # 方块几何体 id
        self._last_pos: Optional[tuple] = None  # 上次写入仿真的位置，用于跳过重复写入
        self._last_rot: Optional[tuple] = None
        self._last_size: Optional[float] = None

    # ---------- Set ----------
    def set_env(self, env: EnvActor) -> None:
        """接收 EnvActor，并记下本方块在仿真中的索引。"""
        self._env = env
        self._qpos_adr = env.cube_qpos_adr
        self._dof_adr = env.cube_dof_adr
        self._geom_id = env.cube_geom_id
        self._last_pos = None
        self._last_rot = None
        self._last_size = None

    def set_pose(self, position: list[float]) -> None:
        self.data.pos = position

    def set_rotation(self, rotation: list[float]) -> None:
        self.data.rot = rotation

    def set_size_mm(self, size_mm: float) -> None:
        self.data.size_mm = size_mm

    # ---------- Get ----------
    def get_id(self) -> int:
        return self.data.id

    @property
    def cube_size_mm(self) -> float:
        """从仿真模型读取方块的实际边长（毫米）。"""
        env = self._env
        if env is None or self._geom_id is None or env.model is None:
            return 0.0
        with env.sim_lock:
            return float(env.model.geom_size[self._geom_id, 0] * 2000.0)

    def get_cube_pose(self) -> tuple[list[float], list[float]]:
        """返回仿真中方块的真实位姿 (pos[3], rot[4])。"""
        env = self._env
        if env is None or self._qpos_adr is None or env.data is None:
            return [], []
        with env.sim_lock:
            START = self._qpos_adr
            data = env.data
            pos = [float(v) for v in data.qpos[START:START + 3]]
            rot = [float(v) for v in data.qpos[START + 3:START + 7]]
            return pos, rot

    # ---------- 其他 ----------
    def reset_position(self) -> None:
        self.set_pose(list(CUBE_INITIAL_POS))

    def apply_to_sim(self) -> None:
        """把当前 CubeData 写进仿真 freejoint；与上次相同时跳过，避免反复清零速度。"""
        env = self._env
        if env is None or self._qpos_adr is None or self._dof_adr is None:
            return
        with env.sim_lock:
            POS = tuple(float(v) for v in self.data.pos)
            ROT = tuple(float(v) for v in self.data.rot) if self.data.rot is not None else self._last_rot
            if ROT is None:
                return
            SIZE = float(self.data.size_mm)
            data = env.data
            if data is None:
                return
            if POS != self._last_pos or ROT != self._last_rot:
                data.qpos[self._qpos_adr:self._qpos_adr + 3] = POS
                data.qpos[self._qpos_adr + 3:self._qpos_adr + 7] = ROT
                data.qvel[self._dof_adr:self._dof_adr + 6] = 0
                self._last_pos, self._last_rot = POS, ROT
            if SIZE != self._last_size and self._geom_id is not None:
                env.model.geom_size[self._geom_id, :] = SIZE / 2000.0
                self._last_size = SIZE

    def commit_pose_to_sim(self) -> None:
        """原子提交当前位姿，并同步 MuJoCo 派生状态。"""
        env = self._env
        if (
            env is None
            or self._qpos_adr is None
            or self._dof_adr is None
            or env.model is None
            or env.data is None
        ):
            return
        with env.sim_lock:
            POS = tuple(float(v) for v in self.data.pos)
            ROT = tuple(float(v) for v in self.data.rot) if self.data.rot is not None else None
            if ROT is None:
                return
            data = env.data
            data.qpos[self._qpos_adr:self._qpos_adr + 3] = POS
            data.qpos[self._qpos_adr + 3:self._qpos_adr + 7] = ROT
            data.qvel[self._dof_adr:self._dof_adr + 6] = 0
            mujoco.mj_forward(env.model, data)
            self._last_pos, self._last_rot = POS, ROT
