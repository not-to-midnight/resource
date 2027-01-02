"""全局常量与路径。"""

import os
from pathlib import Path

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

# 采集方案 A：开录前给悬停位加小范围随机扰动
# 目的：每集起始观测略有差异（位置、朝向），又不至于离开方块上方太远，
# 模型学的是「从方块上方微调 → 下降 → 夹紧 → 抬升」，而不是复读同一条固定轨迹。
# 采集实例用 SIM_HOVER_PERTURB=0 可关闭，得到方案 B（起手位固定）的数据。
HOVER_PERTURB_ENABLE = os.environ.get("SIM_HOVER_PERTURB", "1") != "0"
HOVER_PERTURB_XY_M = 0.015  # 悬停位水平扰动幅度（±米）
HOVER_PERTURB_Z_M = 0.010  # 悬停位高度扰动幅度（±米）
HOVER_PERTURB_YAW_DEG = 8.0  # 悬停位绕工具轴朝向扰动（±度）
HOVER_PERTURB_SETTLE_S = 0.2  # 扰动到位后停顿时间，让画面稳定再开录

# ---- 固定位采集系统（不扫描）----
# 机械臂每集都从同一个悬停位（方块中心正上方 FIXED_HOVER_M）起手，
# 方块只落在 FIXED_BASE_XY 附近 ±FIXED_CUBE_JITTER_M 的地面上，yaw 只随机 ±FIXED_CUBE_YAW_DEG。
# SIM_PROGRAM=fixed 时由 FixedGraspSimulateManager 自动循环采集。
SIM_PROGRAM = os.environ.get("SIM_PROGRAM", "grasp")  # grasp=原扫描采集；fixed=固定位采集
FIXED_BASE_XY = [0.20, -0.15]  # 方块随机中心（世界坐标，米）
FIXED_CUBE_JITTER_M = 0.03  # 方块相对中心的最大偏移（±米）
FIXED_CUBE_YAW_DEG = 15.0  # 方块 yaw 随机范围（±度）
FIXED_HOVER_M = 0.15  # 起始悬停高度：方块中心正上方 15cm

# ACT 策略推理：与训练数据保持同一套字段（7 维 state、腕部 RGB、任务描述）
# 模型枚举：网页「ACT 抓取」下拉框的选项来源，key 即枚举名 → checkpoint 目录
#   act_v1  ：最早一版（旧数据、旧起手姿态）
#   act_v2  ：方案 B 前身，随机扫描起手（lerobot_merged）
#   act_v2b ：悬停起手、无扰动（lerobot_v2_merged）
#   act_v3a ：方案 A，悬停位加小范围随机扰动后开录
#   act_v3b ：方案 B，沿用原来随机起手的数据重训
#   act_c400 / act_c800 / act_c1200：固定位方案（方块只在固定点 ±3cm，起手悬停 15cm），
#   同一批 1200 集数据按 400 / 800 / 1200 随机抽样训练三版，用于对比数据量影响
_TRAIN_OUTPUT = "/data/lab416/robotdata/train_output"
POLICY_MODELS: dict[str, str] = {
    "act_v1": f"{_TRAIN_OUTPUT}/act_v1/checkpoints/030000/pretrained_model",
    "act_v2": f"{_TRAIN_OUTPUT}/act_v2/checkpoints/030000/pretrained_model",
    "act_v2b": f"{_TRAIN_OUTPUT}/act_v2b/checkpoints/020000/pretrained_model",
    "act_v3a": f"{_TRAIN_OUTPUT}/act_v3a/checkpoints/020000/pretrained_model",
    "act_v3b": f"{_TRAIN_OUTPUT}/act_v3b/checkpoints/020000/pretrained_model",
    # 固定位方案：采 1200 集，按 400 / 800 / 1200 三个数据量各训一版
    "act_c400": f"{_TRAIN_OUTPUT}/act_c400/checkpoints/020000/pretrained_model",
    "act_c800": f"{_TRAIN_OUTPUT}/act_c800/checkpoints/020000/pretrained_model",
    "act_c1200": f"{_TRAIN_OUTPUT}/act_c1200/checkpoints/020000/pretrained_model",
}
# 各模型训练时的起始悬停高度：固定位方案是 15cm，其余沿用 8cm
POLICY_MODEL_HOVER_M: dict[str, float] = {
    "act_c400": 0.15,
    "act_c800": 0.15,
    "act_c1200": 0.15,
}
POLICY_DEFAULT_MODEL = "act_v2b"
POLICY_CHECKPOINT = POLICY_MODELS[POLICY_DEFAULT_MODEL]
POLICY_TASK = "grasp the cube"
POLICY_ROBOT_TYPE = "mycobot_280_pi"
POLICY_MAX_STEPS = 150  # 30fps 下约 5 秒；到上限仍未把方块抬起即判失败
POLICY_EXEC_STEPS = 5  # 每个 action chunk 只执行前 N 步就重新规划，避免长开环漂移

# 第一人称（腕部）相机：挂在 gripper_base body 上，坐标是夹爪局部系
# pos = [x, y, z]（米）：x=右、y=上、z=前（指尖方向）
WRIST_CAM_POS = [-0.017, 0.0, 0.005]
WRIST_CAM_FOVY_DEG = 70.0  # 垂直视场角（度）

# ---- 多实例并行采集 ----
# 用环境变量 SIM_INSTANCE 区分实例：0 = 主实例（三视角渲染 + 网页手动操作）
# 1..N = 采集实例（只渲染腕部相机，自动循环采集，写各自独立的数据集目录）
SIM_INSTANCE = int(os.environ.get("SIM_INSTANCE", "0"))
SIM_DATASET_TAG = os.environ.get("SIM_DATASET_TAG", "v2")  # 数据方案版本，换方案就换目录避免混采
SERVER_PORT = 8080 + SIM_INSTANCE  # 每个实例一个网页端口，互不抢占
RENDER_VIEWS = SIM_INSTANCE == 0  # 采集实例不渲染固定视角/第三人称，省 CPU
LEROBOT_DIRNAME = (
    f"lerobot_{SIM_DATASET_TAG}" if SIM_INSTANCE == 0 else f"lerobot_{SIM_DATASET_TAG}_ws{SIM_INSTANCE}"
)
AUTO_COLLECT = SIM_INSTANCE > 0 and SIM_PROGRAM == "grasp"  # 采集实例启动即自动循环抓取并录制
AUTO_COLLECT_FIXED = SIM_INSTANCE > 0 and SIM_PROGRAM == "fixed"  # 固定位方案的自动循环采集
AUTO_COLLECT_COUNT = 100000  # 循环次数上限，实际由停止命令/进程退出结束

# Hugging Face 数据集缓存：每个实例一份独立目录，多开时不会互相删对方的缓存
HF_CACHE_ROOT = Path("/data/lab416/robotdata/huggingcache")
HF_DATASETS_CACHE_DIR = HF_CACHE_ROOT / f"datasets_inst{SIM_INSTANCE}"
# 必须在 lerobot / datasets 导入之前设置，Arrow 副本才会落在这个实例目录里
os.environ["HF_DATASETS_CACHE"] = str(HF_DATASETS_CACHE_DIR)
