"""CubeSimulateManager：被抓取方块的业务入口。

实现 BaseService，职责：
- 维护一个或多个方块的状态（CubeData：位置、姿态、是否被夹住）
- 传入的 cube 数据必须是 CubeData 类型（isinstance 强制检查）

等 ACT 模型上线后，识别到方块 → 构造 CubeData → 调 set_pose → 广播给视觉/仿真。
"""

import math
import os
import random
import sys
from typing import Any, Optional

_PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from function.LogicSystem import BaseService
from simulate.config import (
    CUBE_INITIAL_SIZE_MM,
    CUBE_RANDOM_RADIUS_MAX,
    CUBE_RANDOM_RADIUS_MIN,
    CUBE_RANDOM_YAW_MAX_DEG,
    CUBE_RANDOM_YAW_MIN_DEG,
    CUBE_RANDOM_Z,
    CUBE_SPAWN_PIT_JITTER,
    CUBE_SPAWN_PLATFORM_JITTER,
    CUBE_SPAWN_WEIGHTS,
    CUBE_UNREACHABLE_PROB,
    CUBE_UNREACHABLE_RADIUS_MAX,
    CUBE_UNREACHABLE_RADIUS_MIN,
    TERRAIN_PIT_DEPTH,
    TERRAIN_PIT_MAX,
    TERRAIN_PIT_MIN,
    TERRAIN_PLATFORM_HALF_M,
    TERRAIN_PLATFORMS,
)
from simulate.cube_simulate.cube_actor import CubeData, CubeActor
from simulate.env_simulate.env_actor import EnvActor


class CubeSimulateManager(BaseService):
    """方块业务入口。"""

    BODY_NAME = CubeActor.BODY_NAME  # 方块在 MJCF 中的 body 名

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._cubes: dict[int, CubeActor] = {}  # cube_id -> CubeActor
        self._id_count: int = 0
        self._env: Optional[EnvActor] = None  # EnvActor：由 EnvSimulateManager 注入

    def init(self, config: Optional[CubeData] = None) -> None:
        if config is None:
            self.create_actor(CubeData(id=0, pos=[0.0, 0.0, 0.0]))
        else:
            self.create_actor(config)

    def unload(self) -> None:
        self._cubes.clear()

    # ---------- Set ----------
    def set_env(self, env: EnvActor) -> None:
        """接收 EnvSimulateManager 分发来的环境实体，并注入给已有与后续方块。"""
        self._env = env
        for cube in self._cubes.values():
            cube.set_env(env)

    def set_cube_pose(self, pos: list[float], rot: Optional[list[float]] = None, cube_id: int = 0) -> None:
        """把指定 CubeActor 的内存态位姿更新掉（不推仿真 qpos，那是 ArmManager 的事）。"""
        CUBE = self.get_cube_by_id(cube_id)
        CUBE.set_pose(list(pos))
        if rot is not None:
            CUBE.set_rotation(list(rot))

    # ---------- Get ----------
    def get_cube_by_id(self, cube_id: int) -> CubeActor:
        if cube_id not in self._cubes:
            raise KeyError(cube_id)
        return self._cubes[cube_id]

    def get_cubes(self) -> dict[int, CubeActor]:
        return self._cubes

    def get_cube_state(self, cube_id: int = 0) -> dict[str, Any]:
        """返回指定方块的位姿、朝向与尺寸。"""
        CUBE = self.get_cube_by_id(cube_id)
        POS, ROT = CUBE.get_cube_pose()
        YAW_DEG = 0.0
        if len(ROT) == 4:
            W, X, Y, Z = ROT
            YAW_DEG = math.degrees(
                math.atan2(2.0 * (X * Y + W * Z), 1.0 - 2.0 * (Y * Y + Z * Z))
            )
        ROUNDED_YAW_DEG = round(YAW_DEG, 1)
        return {
            "cube_id": cube_id,
            "pos": POS,
            "rot": ROT,
            "yaw_deg": ROUNDED_YAW_DEG,
            "tool_rpy_deg": [180.0, 0.0, ROUNDED_YAW_DEG],
            "size_mm": CUBE.cube_size_mm,
        }

    # ---------- 其他 ----------
    def reset(self) -> None:
        for cube in self._cubes.values():
            cube.reset_position()

    def create_actor(self, config: CubeData) -> None:
        if config.rot is None:
            config.rot = self._random_yaw_quaternion()
        config.id = self._id_count
        CUBE = CubeActor(config)
        if self._env is not None:
            CUBE.set_env(self._env)
        self._cubes[self._id_count] = CUBE
        self._id_count += 1

    def randomize_cube(self, cube_id: int = 0) -> dict[str, Any]:
        CUBE = self.get_cube_by_id(cube_id)
        if random.random() < CUBE_UNREACHABLE_PROB:
            # 故意放到够不到的地方：仍放在地面，不参与台阶/坑的分布
            RADIUS = random.uniform(CUBE_UNREACHABLE_RADIUS_MIN, CUBE_UNREACHABLE_RADIUS_MAX)
            AZIMUTH = random.uniform(-math.pi, math.pi)
            POS = [RADIUS * math.cos(AZIMUTH), RADIUS * math.sin(AZIMUTH), CUBE_RANDOM_Z]
            SURFACE, EXPECTED = "ground_out_of_reach", False
        else:
            SURFACE, POS = self._pick_spawn_pose()
            EXPECTED = True

        ROT = self._random_yaw_quaternion()
        CUBE.set_pose(POS)
        CUBE.set_rotation(ROT)
        CUBE.apply_to_sim()
        if self._env is not None:
            self._env.forward()

        W, X, Y, Z = ROT
        YAW_DEG = round(
            math.degrees(math.atan2(2.0 * (X * Y + W * Z), 1.0 - 2.0 * (Y * Y + Z * Z))),
            1,
        )
        return {
            "cube_id": cube_id,
            "pos": POS,
            "rot": ROT,
            "yaw_deg": YAW_DEG,
            "tool_rpy_deg": [180.0, 0.0, YAW_DEG],
            "size_mm": CUBE.cube_size_mm,
            "surface": SURFACE,
            "radius": math.hypot(POS[0], POS[1]),
            "azimuth_deg": math.degrees(math.atan2(POS[1], POS[0])),
            "expected_reachable": EXPECTED,
        }

    @staticmethod
    def _pick_spawn_pose() -> tuple[str, list[float]]:
        """按权重挑一个放置面，返回 (面名, 世界坐标)。

        ground   地面（环形可达区，避开台阶与坑口）
        platform 台阶台面，z = 台面高度 + 半个 cube
        pit      坑底，z = -坑深 + 半个 cube
        """
        HALF = CUBE_INITIAL_SIZE_MM / 2000.0
        NAMES = list(CUBE_SPAWN_WEIGHTS.keys())
        SURFACE = random.choices(NAMES, weights=list(CUBE_SPAWN_WEIGHTS.values()), k=1)[0]

        if SURFACE == "platform":
            STEP = random.choice(TERRAIN_PLATFORMS)
            X, Y = STEP["pos"]
            return "platform", [
                X + random.uniform(-CUBE_SPAWN_PLATFORM_JITTER, CUBE_SPAWN_PLATFORM_JITTER),
                Y + random.uniform(-CUBE_SPAWN_PLATFORM_JITTER, CUBE_SPAWN_PLATFORM_JITTER),
                STEP["height"] + HALF,
            ]
        if SURFACE == "pit":
            CX = (TERRAIN_PIT_MIN[0] + TERRAIN_PIT_MAX[0]) / 2.0
            CY = (TERRAIN_PIT_MIN[1] + TERRAIN_PIT_MAX[1]) / 2.0
            return "pit", [
                CX + random.uniform(-CUBE_SPAWN_PIT_JITTER[0], CUBE_SPAWN_PIT_JITTER[0]),
                CY + random.uniform(-CUBE_SPAWN_PIT_JITTER[1], CUBE_SPAWN_PIT_JITTER[1]),
                -TERRAIN_PIT_DEPTH + HALF,
            ]

        for _ in range(30):
            RADIUS = random.uniform(CUBE_RANDOM_RADIUS_MIN, CUBE_RANDOM_RADIUS_MAX)
            AZIMUTH = random.uniform(-math.pi, math.pi)
            X, Y = RADIUS * math.cos(AZIMUTH), RADIUS * math.sin(AZIMUTH)
            IN_PIT = (
                TERRAIN_PIT_MIN[0] - HALF < X < TERRAIN_PIT_MAX[0] + HALF
                and TERRAIN_PIT_MIN[1] - HALF < Y < TERRAIN_PIT_MAX[1] + HALF
            )
            IN_STEP = any(
                abs(X - step["pos"][0]) < TERRAIN_PLATFORM_HALF_M + HALF
                and abs(Y - step["pos"][1]) < TERRAIN_PLATFORM_HALF_M + HALF
                for step in TERRAIN_PLATFORMS
            )
            if not IN_PIT and not IN_STEP:
                return "ground", [X, Y, CUBE_RANDOM_Z]
        # 兜底：坑底一定是空地
        CX = (TERRAIN_PIT_MIN[0] + TERRAIN_PIT_MAX[0]) / 2.0
        CY = (TERRAIN_PIT_MIN[1] + TERRAIN_PIT_MAX[1]) / 2.0
        return "pit", [CX, CY, -TERRAIN_PIT_DEPTH + HALF]

    @staticmethod
    def _random_yaw_quaternion() -> list[float]:
        """只绕世界 Z 轴随机旋转，避免方块翻转后穿地。"""
        HALF_YAW = math.radians(
            random.uniform(CUBE_RANDOM_YAW_MIN_DEG, CUBE_RANDOM_YAW_MAX_DEG)
        ) / 2.0
        return [math.cos(HALF_YAW), 0.0, 0.0, math.sin(HALF_YAW)]
