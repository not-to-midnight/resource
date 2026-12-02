"""EnvSimulateManager：MuJoCo 仿真环境业务入口。

职责：
- 构建全局唯一的仿真环境（机械臂 + 方块 + 相机）
- 解析机械臂与方块在 qpos / qvel 中的索引
- 通过 LogicSystem 把环境实体分发给 ArmActor / CubeActor
- 管理仿真步进与渲染线程
"""

import os
import sys
import threading

import mujoco

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from function.LogicSystem import BaseService, LogicSystem
from function.TaskHandle import TaskHandle
from function.TaskSystem import TaskSystem
from simulate.config import MESH_DIR, URDF
from simulate.cube_simulate.cube_simulate_manager import CubeSimulateManager
from simulate.env_simulate.env_actor import EnvActor
from simulate.env_simulate.render.mjcf import build_mjcf
from simulate.env_simulate.render.render import render_loop


class EnvSimulateManager(BaseService):
    """仿真环境管理器（由 LogicSystem 驱动生命周期）。"""

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._actor: EnvActor = EnvActor()
        self._init_lock: threading.Lock = threading.Lock()
        self._running: bool = False

    def init(self, *args: object, **kwargs: object) -> None:
        self._build_env()
        self._distribute()
        self.start()

    def unload(self) -> None:
        self.stop()

    def start(self) -> None:
        if self._running:
            return

        from simulate.arm_simulate.arm_manager import ArmSimulateManager

        ARM_ACTOR = LogicSystem.getInstance().get(ArmSimulateManager).actor
        CUBE_ACTOR = LogicSystem.getInstance().get(CubeSimulateManager).get_cubes().get(0)

        STOP_EVENT = threading.Event()

        def run() -> None:
            render_loop(STOP_EVENT, self._actor, ARM_ACTOR, CUBE_ACTOR)

        HANDLE = TaskHandle("env-render", run, STOP_EVENT)
        TaskSystem.getInstance().submit(HANDLE)
        self._running = True

    def stop(self) -> None:
        if not self._running:
            return
        self._running = False
        TASK_SYSTEM = TaskSystem.getInstance()
        try:
            TASK = TASK_SYSTEM.get_task_by_name("env-render")
        except KeyError:
            pass
        else:
            TASK_ID = TASK.task_id
            if TASK_ID is not None:
                TASK_SYSTEM.cancel(TASK_ID)
                TASK.join(timeout_s=2.0)
        print("[EnvSimulate] 已停止")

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

            from simulate.arm_simulate.arm_manager import ArmSimulateManager

            # 配置归各自 Actor 所有，这里只取用
            ARM_JOINT_COUNT = LogicSystem.getInstance().get(ArmSimulateManager).actor.JOINT_COUNT
            CUBE_BODY_NAME = LogicSystem.getInstance().get(CubeSimulateManager).BODY_NAME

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
        from simulate.arm_simulate.arm_manager import ArmSimulateManager

        ACTOR = self._actor
        if LogicSystem.getInstance().has(ArmSimulateManager):
            # ArmActor 构造早于索引解析，这里在索引就绪后重新同步一次
            LogicSystem.getInstance().get(ArmSimulateManager).actor.set_env()
        if LogicSystem.getInstance().has(CubeSimulateManager):
            LogicSystem.getInstance().get(CubeSimulateManager).set_env(ACTOR)
