"""仿真渲染与模型生成工具。

模块：
- render : 仿真步进 + 视角渲染（MJPEG 帧编码）
- mjcf   : URDF -> MJCF 模型生成（含平行夹爪与相机）
"""

import os

# 必须在 import mujoco 之前指定渲染后端；本包任何子模块都会先执行这里
os.environ.setdefault("MUJOCO_GL", "egl")
