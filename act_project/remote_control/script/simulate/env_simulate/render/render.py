import threading
from typing import Any, Optional

import mujoco
from simulate.arm_simulate.arm_actor import ArmActor
from simulate.config import FPS, HEIGHT, WIDTH
from simulate.cube_simulate.cube_actor import CubeActor
from simulate.env_simulate.env_actor import EnvActor

# cv2 可选——没有就用 PIL 兜底做 JPEG 编码
try:
    import cv2 as _cv2

    def _encode_jpeg(rgb: Any) -> bytes:
        bgr = _cv2.cvtColor(rgb, _cv2.COLOR_RGB2BGR)
        _, buf = _cv2.imencode('.jpg', bgr, [int(_cv2.IMWRITE_JPEG_QUALITY), 80])
        return buf.tobytes()
except ImportError:
    from PIL import Image as _PILImage
    import io as _io

    def _encode_jpeg(rgb: Any) -> bytes:
        pil = _PILImage.fromarray(rgb, mode='RGB')
        out = _io.BytesIO()
        pil.save(out, format='JPEG', quality=80)
        return out.getvalue()


def render_loop(
    stop_event: threading.Event,
    env: EnvActor,
    actor: ArmActor,
    cube_actor: Optional[CubeActor] = None,
    render_views: bool = True,
) -> None:
    """render_views=False 时只渲染腕部相机：采集实例不需要固定视角/第三人称画面。"""
    try:
        MODEL = env.model
        wrist_renderer = mujoco.Renderer(MODEL, HEIGHT, WIDTH)
        renderer = mujoco.Renderer(MODEL, HEIGHT, WIDTH) if render_views else None
        chase_renderer = mujoco.Renderer(MODEL, HEIGHT, WIDTH) if render_views else None
    except Exception as e:
        import traceback
        print(f"[render] 模型初始化失败: {e}")
        traceback.print_exc()
        return

    cam = mujoco.MjvCamera()
    cam.lookat[:] = [0.0, 0.0, 0.20]
    cam.distance = 1.15
    cam.azimuth = 135
    cam.elevation = -22

    WRIST_CAM_ID = mujoco.mj_name2id(MODEL, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_cam")

    SUBSTEPS = max(1, round((1.0 / FPS) / MODEL.opt.timestep))  # timestep物理步长比如说0.002秒

    # 首次渲染前，把 CubeActor 的内存态与仿真真值对齐，再写回仿真
    if cube_actor is not None:
        CUBE_POS, CUBE_ROT = cube_actor.get_cube_pose()
        cube_actor.set_pose(CUBE_POS)
        if cube_actor.data.rot is None:
            cube_actor.set_rotation(CUBE_ROT)
        cube_actor.set_size_mm(cube_actor.cube_size_mm)
        cube_actor.apply_to_sim()
        env.forward()

    while not stop_event.is_set():
        actor.apply_to_sim()  # 臂控制量写进仿真
        if cube_actor is not None:
            cube_actor.apply_to_sim()
        env.step(SUBSTEPS)  # 仿真步进/物理模拟计算

        renderer_frame = b""
        chase_frame = b""
        if render_views:
            renderer.update_scene(env.data, camera=cam)
            renderer_frame = _encode_jpeg(renderer.render())

        # 腕部相机参数可在线调节：渲染前把最新 pos/fovy 写进模型并重算相机世界位姿
        # 注意：mjModel.cam_fovy 的单位是度（不是弧度）
        WPOS, WFOVY = actor.get_wrist_cam()
        MODEL.cam_pos[WRIST_CAM_ID] = WPOS
        MODEL.cam_fovy[WRIST_CAM_ID] = WFOVY
        env.forward()

        wrist_renderer.update_scene(env.data, camera="wrist_cam")
        wrist_jpg_bytes = _encode_jpeg(wrist_renderer.render())

        if render_views:
            chase_renderer.update_scene(env.data, camera="chase_cam")
            chase_frame = _encode_jpeg(chase_renderer.render())

        actor.set_frames(renderer_frame, wrist_jpg_bytes, chase_frame)

        if stop_event.wait(1.0 / FPS):
            return
