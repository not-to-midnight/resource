"""EnvSimulateManager：MuJoCo 仿真环境业务入口。

职责：
- 构建全局唯一的仿真环境（机械臂 + 方块 + 相机）
- 解析机械臂与方块在 qpos / qvel 中的索引
- 通过 LogicSys 把环境实体分发给 ArmActor / CubeActor
"""

import os
import sys
import threading

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from function.LogicSystem import BaseService
from simulate.config import MESH_DIR, URDF
from simulate.simulate_tool.render.mjcf import build_mjcf
from simulate.env_simulate.env_actor import EnvActor


class EnvSimulateManager(BaseService):
    """仿真环境管理器（由 LogicSys 驱动生命周期）。"""

    def __init__(self) -> None:
        self._actor: EnvActor = EnvActor()
        self._init_lock: threading.Lock = threading.Lock()

    # ---------- 生命周期 ----------
    def init(self, *args, **kwargs) -> None:
        self._build_env()
        self._distribute()

    def unload(self) -> None:
        self._actor = None

    # ---------- Get ----------
    @property
    def actor(self) -> EnvActor:
        return self._actor

    # ---------- 其他 ----------
    def _build_env(self) -> None:
        """构建模型与数据，解析各实体的 qpos / qvel 索引。"""
        with self._init_lock:
            if self._actor.model is not None:
                return

            import mujoco
            from function.LogicSystem import LogicSys
            from simulate.arm_simulate.arm_manager import ArmSimulateManager
            from simulate.cube_simulate.cube_simulate_manager import CubeSimulateManager

            # 配置归各自 Actor 所有，这里只取用
            ARM_JOINT_COUNT = LogicSys.get(ArmSimulateManager).actor.JOINT_COUNT
            CUBE_BODY_NAME = LogicSys.get(CubeSimulateManager).BODY_NAME

            MJCF = build_mjcf(URDF, MESH_DIR, cube_body_name=CUBE_BODY_NAME)
            with open("/tmp/mycobot_mjcf.xml", "w") as f:
                f.write(MJCF)  # 留一份便于排查

            MODEL = mujoco.MjModel.from_xml_string(MJCF)
            DATA = mujoco.MjData(MODEL)

            ACTOR = self._actor
            ACTOR.set_sim(MODEL, DATA)

            JOINT_IDS = [
                int(MODEL.actuator_trnid[i, 0])
                for i in range(ARM_JOINT_COUNT)
            ]
            ACTOR.set_arm_index(
                [int(MODEL.jnt_qposadr[j]) for j in JOINT_IDS],
                [int(MODEL.jnt_dofadr[j]) for j in JOINT_IDS],
            )

            BODY_ID = mujoco.mj_name2id(
                MODEL, mujoco.mjtObj.mjOBJ_BODY, CUBE_BODY_NAME
            )
            if BODY_ID >= 0:
                JOINT_ID = int(MODEL.body_jntadr[BODY_ID])
                ACTOR.set_cube_index(
                    int(MODEL.jnt_qposadr[JOINT_ID]),
                    int(MODEL.jnt_dofadr[JOINT_ID]),
                    int(MODEL.body_geomadr[BODY_ID]),
                )

            ACTOR.forward()

    def _distribute(self) -> None:
        """把环境实体交给各业务 Actor 持有。"""
        from function.LogicSystem import LogicSys
        from simulate.arm_simulate.arm_manager import ArmSimulateManager
        from simulate.cube_simulate.cube_simulate_manager import CubeSimulateManager

        ACTOR = self._actor
        if LogicSys.has(ArmSimulateManager):
            # ArmActor 构造早于索引解析，这里在索引就绪后重新同步一次
            LogicSys.get(ArmSimulateManager).actor.set_env()
        if LogicSys.has(CubeSimulateManager):
            LogicSys.get(CubeSimulateManager).set_env(ACTOR)
