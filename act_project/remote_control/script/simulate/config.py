"""全局常量与路径。"""

import os

WIDTH, HEIGHT, FPS = 640, 480, 30
URDF = (
    "/home/lab416/resource/act_project/clones/mycobot_ros"
    "/mycobot_description/urdf/mycobot_pi/mycobot_urdf.urdf"
)
MESH_DIR = os.path.dirname(URDF)
JOINT_LIMIT = 3.14

# Cube 初始状态
# 初始方块放在坑外的平地（坑口 x 0.12~0.24 / y -0.10~0.10），避免一上电就掉进坑底
CUBE_INITIAL_POS = [0.20, -0.15, 0.012]  # 世界坐标，米
CUBE_INITIAL_SIZE_MM = 24.0  # 边长，毫米
# 随机位置：以底座为圆心的整圈圆环，不再限制在正前方
# 半径 [0.22, 0.27] 已用当前模型按 12 个方位 × Yaw [-45, 0, 45] 验证整圈可达
CUBE_RANDOM_RADIUS_MIN = 0.22
CUBE_RANDOM_RADIUS_MAX = 0.27
CUBE_RANDOM_Z = 0.012
# 有 10% 概率故意放到可达范围之外，用于产生并标注“不能够到”的样本
CUBE_UNREACHABLE_PROB = 0.10
CUBE_UNREACHABLE_RADIUS_MIN = 0.32
CUBE_UNREACHABLE_RADIUS_MAX = 0.40
# 方形 Cube 的 Yaw 以 90° 为周期，此范围已覆盖全部水平朝向
CUBE_RANDOM_YAW_MIN_DEG = -45.0
CUBE_RANDOM_YAW_MAX_DEG = 45.0

# 地形：台阶 + 坑，让 cube 的初始 z 有变化，便于采集多高度数据
# 每个台阶是边长 2 * TERRAIN_PLATFORM_HALF_M 的方台，cube 落在台面上
TERRAIN_PLATFORM_HALF_M = 0.05
# 台阶位置按实测可达扇区（方位角 -90°~+90°）选取，避免放到够不到的背面
TERRAIN_PLATFORMS = [
    {"name": "step_015", "pos": [0.1175, 0.2035], "height": 0.015},#pos为台阶中心
    {"name": "step_030", "pos": [0.1175, -0.2035], "height": 0.030},
    {"name": "step_045", "pos": [0.0, 0.235], "height": 0.045},
]
# 坑：+x 方向的一块方形凹坑（坑口平地面，坑底低 TERRAIN_PIT_DEPTH）
# 靠底座放置，保证机械臂能伸到坑底抓取
TERRAIN_PIT_MIN = [0.12, -0.10]  # x_min, y_min
TERRAIN_PIT_MAX = [0.24, 0.10]  # x_max, y_max
TERRAIN_PIT_DEPTH = 0.03
# cube 放置面权重：地面 / 台阶 / 坑
CUBE_SPAWN_WEIGHTS = {"ground": 0.55, "platform": 0.30, "pit": 0.15}
CUBE_SPAWN_PLATFORM_JITTER = 0.012  # 台面上 cube 相对台心的随机偏移
CUBE_SPAWN_PIT_JITTER = [0.02, 0.05]  # 坑内 cube 相对坑心的随机偏移 x/y

# Arm 初始控制状态
ARM_INITIAL_ANGLES_DEG = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
ARM_INITIAL_GRIPPER_MM = 0.0

# 网页 IK 默认值
IK_INITIAL_POS = [0.20, -0.15, 0.14]
IK_INITIAL_GRIPPER_MM = 20.0  # 两指开口闭合到 20mm，压住 24mm cube（每侧 2mm 压缩量）
IK_INITIAL_RPY_DEG = [180.0, 0.0, 0.0]  # 固定轴 RPY；默认工具轴朝下

# IK 抓取策略：悬停到 cube 正上方 → 下降抓取 → 抬升
IK_APPROACH_OPEN_MM = 36.0  # 悬停/下降时的开口：比 24mm cube 每侧留 6mm，避免下落时蹭到方块
IK_PREGRASP_HOVER_M = 0.08  # 抓取前悬停在 cube 中心正上方的高度（米）
# 抓取时 tcp 相对 cube 中心低多少。tcp 在指尖端面、指腹最下端，指腹向法兰方向
# 延伸 30mm；低 10mm 时指腹覆盖 cube 侧面 22/24，指腹底边离放置面 2mm，
# 地面 / 台阶台面 / 坑底都不会挡住指腹
IK_GRASP_TCP_BELOW_M = 0.010#
IK_GRASP_LIFT_M = 0.08  # 抓取后沿世界 Z 抬升的高度（米）

# 第一人称（腕部）相机：挂在 gripper_base body 上，坐标是夹爪局部系
# pos = [x, y, z]（米）：x=右、y=上、z=前（指尖方向）
WRIST_CAM_POS = [-0.017, 0.0, 0.009]
WRIST_CAM_FOVY_DEG = 59.0  # 垂直视场角（度）
