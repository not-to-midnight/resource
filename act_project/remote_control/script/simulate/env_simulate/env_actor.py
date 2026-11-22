"""EnvActor：MuJoCo 仿真环境实体。

职责仅限：持有全局唯一的 MjModel / MjData，以及臂/方块在 qpos / qvel 中的索引；
提供 step / forward 与只读查询。模型构建与索引解析由 EnvSimulateManager 完成后注入；
臂控制量、方块位姿的写入分别由 ArmActor / CubeActor 各自负责，本层不提供写入入口。
"""

import threading
from typing import Any, Optional


class EnvActor:

    def __init__(self) -> None:

        self._model: Optional[Any] = None
        self._data: Optional[Any] = None
        self._lock: threading.RLock = threading.RLock()

        self.arm_qpos_adr: list[int] = []  # 臂关节在 qpos 中的索引
        self.arm_dof_adr: list[int] = []  # 臂关节在 qvel 中的索引
        self.cube_qpos_adr: Optional[int] = None  # 方块 freejoint 在 qpos 中的起始索引
        self.cube_dof_adr: Optional[int] = None  # 方块 freejoint 在 qvel 中的起始索引
        self.cube_geom_id: Optional[int] = None  # 方块几何体 id


    # ---------- Set ----------
    def set_sim(self, model: Any, data: Any) -> None:
        with self._lock:
            self._model = model
            self._data = data

    def set_arm_index(self, qpos_adr: list[int], dof_adr: list[int]) -> None:
        with self._lock:
            self.arm_qpos_adr = list(qpos_adr)
            self.arm_dof_adr = list(dof_adr)

    def set_cube_index(self, qpos_adr: int, dof_adr: int, geom_id: int) -> None:
        with self._lock:
            self.cube_qpos_adr = int(qpos_adr)
            self.cube_dof_adr = int(dof_adr)
            self.cube_geom_id = int(geom_id)

    # ---------- Get ----------
    @property
    def model(self) -> Optional[Any]:
        return self._model

    @property
    def data(self) -> Optional[Any]:
        return self._data

    @property
    def sim_lock(self) -> threading.RLock:
        return self._lock

    # ---------- 其他 ----------
    def step(self, substeps: int) -> None:
        import mujoco

        with self._lock:
            for _ in range(substeps):
                mujoco.mj_step(self._model, self._data)

    def forward(self) -> None:
        import mujoco

        with self._lock:
            mujoco.mj_forward(self._model, self._data)

    # 方块位姿 / 尺寸的读写由 CubeActor 负责，本层不提供相关接口。


