"""MuJoCo 仿真环境包：EnvActor + EnvSimulateManager。"""

import os

# 必须在 import mujoco 之前指定渲染后端；包内任何子模块都会先执行这里
os.environ.setdefault("MUJOCO_GL", "egl")
