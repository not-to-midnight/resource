"""机器人执行端（Server）——运行在机械臂本体（树莓派/控制盒）上。

职责：打开本地串口控制 myCobot，监听 TCP 端口，接收 4080 服务器下发的
6 个关节角并执行，然后回传 ACK。

用法：
    python3 robot_server.py                 # 连接真实机械臂
    python3 robot_server.py --dry-run       # 不连硬件，只打印（单机联调网络）
    python3 robot_server.py --port 8888 --speed 20
"""

import argparse
import ctypes
import json
import os
import signal
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import List, Optional

DEFAULT_PORT = 8888
DEFAULT_CAMERA_PORT = 8889
JOINT_COUNT = 6

# 工作/初始姿态与安全折叠姿态（用户实测的 6 关节角，单位：度）
WORK_ANGLES = [0.52, -0.26, -0.08, -1.23, -0.35, 45]
REST_ANGLES = [-80.77, -137.28, 150.02, 47.19, -138.42, -20.47]
# 夹爪实测反馈：-73° 完全张开，92° 完全夹紧。
GRIPPER_OPEN_ANGLE = -73
GRIPPER_CLOSE_ANGLE = 92
GRIPPER_OPEN_VALUE = 255
GRIPPER_CLOSE_VALUE = 0


class Arm:
    """机械臂执行器；dry_run 时只打印，便于在没有硬件的机器上验证链路。"""

    def __init__(self, dry_run: bool, speed: int) -> None:
        self.dry_run = dry_run
        self.speed = speed
        self.mc = None
        # dry_run 下没有硬件，用这个记录"虚拟姿态"，好让 get_angles 有东西返回
        self._dry_angles = [0.0] * JOINT_COUNT
        self._dry_gripper_value = 0
        # 只有按下 1 并成功到达工作姿态后，才允许关节和夹爪控制。
        self._work_enabled = False
        self._released = False
        # 这套固件在 release_all_servos() 后 is_servo_enable() 仍可能返回 1，
        # 因此上力状态按本程序实际执行成功的 power/release 指令跟踪。
        self._servo_enabled: Optional[bool] = None
        self._gripper_enabled: Optional[bool] = None

        if dry_run:
            return

        try:
            from pymycobot.mycobot import MyCobot
        except ImportError:
            raise SystemExit(
                "未安装 pymycobot，请先在机器人端执行：pip install pymycobot\n"
                "（若只想验证网络链路，可加 --dry-run）"
            )

        self.mc = MyCobot("/dev/arm", 115200)
        print("机械臂已连接；按控制端 1 上电并进入工作姿态")

    def move(self, angles: List[float]) -> None:
        if not self._work_enabled:
            raise RuntimeError("机械臂未处于工作状态，请先按 1")
        if self.dry_run:
            self._dry_angles = list(angles)
            print(f"[dry-run] send_angles({angles}, {self.speed})")
            return
        self.mc.send_angles(angles, self.speed)

    def get_angles(self) -> List[float]:
        """读取当前 6 个关节角（度）。控制端启动时用它同步真实姿态。"""
        if self.dry_run:
            return list(self._dry_angles)
        return [float(v) for v in self.mc.get_angles()]

    def get_gripper_value(self) -> int:
        """读取夹爪专用接口反馈，保持设备返回的有符号格式。"""
        if self.dry_run:
            return self._dry_gripper_value
        return int(self.mc.get_gripper_value())

    def get_servo_enabled(self) -> List[Optional[bool]]:
        """返回本程序最后一次成功执行的六轴上力/松力状态。"""
        return [self._servo_enabled] * JOINT_COUNT

    def stop(self) -> None:
        """急停。"""
        if self.dry_run:
            print("[dry-run] stop()")
        else:
            self.mc.stop()

    def set_gripper(self, opening: bool) -> None:
        """夹爪开合：opening=True 张开，False 夹紧。

        速度取 50（0~100）；卸力状态下舵机没力，先重新上电再动作。
        """
        if not self._work_enabled:
            raise RuntimeError("机械臂未处于工作状态，请先按 1")
        self._gripper_enabled = True
        if self.dry_run:
            self._dry_gripper_value = -73 if opening else 92
            action = "set_gripper_value(255, 50)" if opening else "set_gripper_state(1, 50)"
            print(f"[dry-run] {action}")
            return
        if opening:
            self.mc.set_gripper_value(GRIPPER_OPEN_VALUE, 50)
        else:
            self.mc.set_gripper_state(1, 50)

    def set_gripper_angle(self, angle: float) -> None:
        """按实测角度区间调整夹爪；-73° 张开，92° 夹紧。"""
        if not self._work_enabled:
            raise RuntimeError("机械臂未处于工作状态，请先按 1")
        if not GRIPPER_OPEN_ANGLE <= angle <= GRIPPER_CLOSE_ANGLE:
            raise ValueError(
                f"夹爪角度必须在 {GRIPPER_OPEN_ANGLE}°~{GRIPPER_CLOSE_ANGLE}°"
            )
        ratio = (angle - GRIPPER_OPEN_ANGLE) / (
            GRIPPER_CLOSE_ANGLE - GRIPPER_OPEN_ANGLE
        )
        value = round(GRIPPER_OPEN_VALUE + ratio * (
            GRIPPER_CLOSE_VALUE - GRIPPER_OPEN_VALUE
        ))
        self._gripper_enabled = True
        if self.dry_run:
            self._dry_gripper_value = round(angle)
            print(f"[dry-run] set_gripper_value({value}, 50)")
            return
        self.mc.set_gripper_value(value, 50)

    def _wait_angles(self, target: List[float], timeout: float = 20.0, tolerance: float = 3.0) -> bool:
        """轮询真实关节角，全部关节进入容差后才算到位。"""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            current = self.get_angles()
            if len(current) == JOINT_COUNT and all(
                abs(actual - expected) <= tolerance
                for actual, expected in zip(current, target)
            ):
                return True
            time.sleep(0.2)
        return False

    def _move_and_wait(self, target: List[float], label: str, timeout: float = 30.0) -> None:
        """下发关节目标并等待到位；失败时报告每个关节的误差。"""
        self.mc.send_angles(target, 15)
        if self._wait_angles(target, timeout=timeout):
            return
        current = self.get_angles()
        errors = [round(actual - expected, 2) for actual, expected in zip(current, target)]
        raise RuntimeError(
            f"{label} {timeout:.0f} 秒未到位；当前角度={current}，"
            f"目标角度={target}，各轴误差={errors}"
        )

    def go_to_work_pose(self) -> None:
        """按 1：上电锁轴并移动到工作/初始关节姿态。"""
        if self.dry_run:
            print(f"[dry-run] power_on(); send_angles({WORK_ANGLES}, 15)")
            self._dry_angles = list(WORK_ANGLES)
            self._released = False
            self._servo_enabled = True
            self._gripper_enabled = True
            self._work_enabled = True
            return
        self.mc.power_on()
        time.sleep(0.5)
        self._released = False
        self._servo_enabled = True
        self._gripper_enabled = True
        self._work_enabled = False
        self._move_and_wait(WORK_ANGLES, "工作姿态")
        self.mc.set_color(0, 0, 255)  # 蓝灯：工作中
        self._work_enabled = True

    def go_to_rest_pose(self) -> None:
        """休息姿态：确认折叠到位后才卸力 + 绿灯。"""
        if self._released:
            print("机械臂已经处于安全卸力状态")
            return
        if not self._work_enabled:
            raise RuntimeError("机械臂尚未按 1 启动，不能执行安全复位")
        if self.dry_run:
            print(f"[dry-run] send_angles({WORK_ANGLES}, 15)")
            print(f"[dry-run] send_angles({REST_ANGLES}, 15) + release_servo(7) + release_all_servos()")
            self._dry_angles = list(REST_ANGLES)
            self._released = True
            self._servo_enabled = False
            self._gripper_enabled = False
            self._work_enabled = False
            return
        self.mc.power_on()
        time.sleep(0.5)
        self._released = False
        self._work_enabled = False
        print("第一段：正在返回工作/初始姿态...")
        self._move_and_wait(WORK_ANGLES, "工作/初始姿态")
        print("第二段：正在移动到安全折叠姿态...")
        self._move_and_wait(REST_ANGLES, "安全折叠姿态")
        print("已确认到达安全姿态，正在释放夹爪和六轴舵机...")
        self.mc.release_servo(7)
        self.mc.release_all_servos()
        self._released = True
        self._servo_enabled = False
        self._gripper_enabled = False
        self._work_enabled = False
        self.mc.set_color(0, 255, 0)  # 绿灯：安全且已卸力
        print("已折叠到位并卸力")


class Base:
    """底盘（2 轮毂电机 + 2 万向轮），通过 ROS /cmd_vel 控制。

    底盘需要持续收到速度指令，否则驱动会超时停车，所以这里起一个后台线程
    以固定频率重复发布当前速度；按键只负责修改目标速度。
    """

    TOPIC = "/cmd_vel"
    RATE_HZ = 10

    def __init__(self, dry_run: bool) -> None:
        self.dry_run = dry_run
        self._vx = 0.0
        self._wz = 0.0
        self._lock = threading.Lock()
        self._pub = None
        self._twist_cls = None
        self.available = False

        if dry_run:
            return

        try:
            import rospy
            from geometry_msgs.msg import Twist
        except ImportError:
            print("未检测到 ROS 环境（rospy / geometry_msgs），底盘控制不可用，仅机械臂可动")
            return

        self._rospy = rospy
        self._twist_cls = Twist
        if not rospy.core.is_initialized():
            rospy.init_node("br280_teleop", anonymous=True)
        self._pub = rospy.Publisher(self.TOPIC, Twist, queue_size=1)
        self.available = True
        threading.Thread(target=self._publish_loop, daemon=True).start()
        print(f"底盘已就绪，发布话题 {self.TOPIC}")

    def _publish_loop(self) -> None:
        rate = self._rospy.Rate(self.RATE_HZ)
        while not self._rospy.is_shutdown():
            with self._lock:
                vx, wz = self._vx, self._wz
            msg = self._twist_cls()
            msg.linear.x = vx
            msg.angular.z = wz
            self._pub.publish(msg)
            rate.sleep()

    def set_speed(self, vx: float, wz: float) -> None:
        """设置目标线速度(m/s)与角速度(rad/s)；都传 0 即停车。"""
        with self._lock:
            self._vx = float(vx)
            self._wz = float(wz)
        if self.dry_run:
            print(f"[dry-run] base vx={vx:.2f} m/s, wz={wz:.2f} rad/s")
        elif not self.available:
            print(f"[base 不可用] vx={vx:.2f} m/s, wz={wz:.2f} rad/s")
        else:
            print(f"底盘: vx={vx:.2f} m/s, wz={wz:.2f} rad/s")

    def stop(self) -> None:
        self.set_speed(0.0, 0.0)


class CameraStream:
    """按需打开 V4L2 摄像头，只保留最新 JPEG 帧。"""

    def __init__(self, name: str, device: str, width: int, height: int, fps: int) -> None:
        self.name = name
        self.device = device
        self.width = width
        self.height = height
        self.fps = fps
        self._capture = None
        self._frame: Optional[bytes] = None
        self._error: Optional[str] = None
        self._clients = 0
        self._condition = threading.Condition()
        self._thread: Optional[threading.Thread] = None

    def acquire(self) -> None:
        with self._condition:
            self._clients += 1
            if self._thread is None or not self._thread.is_alive():
                self._error = None
                self._thread = threading.Thread(target=self._capture_loop, daemon=True)
                self._thread.start()

    def release(self) -> None:
        with self._condition:
            self._clients = max(0, self._clients - 1)
            self._condition.notify_all()

    def wait_frame(self, previous: Optional[bytes], timeout: float = 2.0) -> Optional[bytes]:
        with self._condition:
            self._condition.wait_for(
                lambda: self._frame is not None and self._frame is not previous or self._error,
                timeout=timeout,
            )
            if self._error:
                raise RuntimeError(self._error)
            return self._frame

    def _capture_loop(self) -> None:
        process = None
        try:
            command = [
                "ffmpeg", "-hide_banner", "-loglevel", "error",
                "-fflags", "nobuffer", "-flags", "low_delay",
                "-f", "v4l2", "-input_format", "mjpeg",
                "-video_size", f"{self.width}x{self.height}",
                "-framerate", str(self.fps), "-i", self.device,
                "-an", "-c:v", "copy", "-f", "image2pipe", "pipe:1",
            ]
            def terminate_with_parent() -> None:
                if os.name == "posix":
                    ctypes.CDLL(None).prctl(1, signal.SIGTERM)

            process = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                bufsize=0,
                preexec_fn=terminate_with_parent,
            )
            self._capture = process
            buffer = bytearray()
            while True:
                with self._condition:
                    if self._clients == 0:
                        break
                chunk = process.stdout.read(16384)
                if not chunk:
                    error = process.stderr.read().decode("utf-8", "replace").strip()
                    raise RuntimeError(error or f"{self.name}读取画面失败（{self.device}）")
                buffer.extend(chunk)
                while True:
                    start = buffer.find(b"\xff\xd8")
                    end = buffer.find(b"\xff\xd9", start + 2) if start >= 0 else -1
                    if start < 0 or end < 0:
                        if start > 0:
                            del buffer[:start]
                        break
                    frame = bytes(buffer[start:end + 2])
                    del buffer[:end + 2]
                    with self._condition:
                        self._frame = frame
                        self._condition.notify_all()
        except Exception as exc:
            with self._condition:
                self._error = str(exc)
                self._condition.notify_all()
        finally:
            if process is not None and process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
            self._capture = None
            with self._condition:
                self._thread = None
                self._frame = None


class CameraHandler(BaseHTTPRequestHandler):
    cameras: dict

    def do_GET(self) -> None:
        key = self.path.split("?", 1)[0].removeprefix("/")
        camera = self.cameras.get(key)
        if camera is None:
            self.send_error(404, "camera not found")
            return
        camera.acquire()
        try:
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Pragma", "no-cache")
            self.end_headers()
            previous = None
            while True:
                frame = camera.wait_frame(previous)
                if frame is None or frame is previous:
                    continue
                previous = frame
                self.wfile.write(
                    b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                    + str(len(frame)).encode("ascii") + b"\r\n\r\n" + frame + b"\r\n"
                )
                self.wfile.flush()
        except (BrokenPipeError, ConnectionResetError, RuntimeError):
            pass
        finally:
            camera.release()

    def log_message(self, format: str, *args) -> None:
        return


def start_camera_server(port: int, wrist_device: str, front_device: str,
                        width: int, height: int, fps: int) -> ThreadingHTTPServer:
    CameraHandler.cameras = {
        "wrist": CameraStream("腕部相机", wrist_device, width, height, fps),
        "front": CameraStream("前方相机", front_device, width, height, fps),
    }
    server = ThreadingHTTPServer(("0.0.0.0", port), CameraHandler)
    threading.Thread(target=server.serve_forever, name="camera-stream", daemon=True).start()
    print(f"摄像头服务已启动: 0.0.0.0:{port}（按网页勾选后才采集）")
    print(f"  wrist={wrist_device}, front={front_device}, {width}x{height}@{fps}fps")
    return server


def parse_angles(data) -> List[float]:
    """校验并转换为 6 个浮点角度。"""
    if not isinstance(data, list) or len(data) != JOINT_COUNT:
        raise ValueError(f"期望 {JOINT_COUNT} 个关节角的 JSON 数组，收到: {data!r}")
    return [float(v) for v in data]


def arm_state(arm: Arm) -> dict:
    return {
        "ok": True,
        "angles": arm.get_angles(),
        "servo_enabled": arm.get_servo_enabled(),
        "power_state": (
            "unknown" if arm._servo_enabled is None
            else "powered" if arm._servo_enabled
            else "released"
        ),
        "gripper_value": arm.get_gripper_value(),
        "gripper_enabled": arm._gripper_enabled,
        "work_enabled": arm._work_enabled,
    }


def handle_line(payload: str, arm: Arm, base: Base) -> dict:
    """处理一行指令。

    兼容两种格式：
        [10, 20, ...]                       -> 6 个关节角，直接运动（旧协议）
        {"cmd": "get_angles"}               -> 读当前关节角
        {"cmd": "stop"}                     -> 机械臂急停
        {"cmd": "work_pose"}                -> 工作姿态（蓝灯 + 准备坐标）
        {"cmd": "rest_pose"}                -> 折叠 + 卸力（绿灯）
        {"cmd": "gripper_open"}             -> 夹爪张开
        {"cmd": "gripper_close"}            -> 夹爪夹紧
        {"cmd": "base", "vx": 0.1, "wz": 0} -> 底盘速度（m/s, rad/s）
        {"cmd": "base_stop"}                -> 底盘停车
    """
    data = json.loads(payload)
    if isinstance(data, dict):
        cmd = data.get("cmd")
        if cmd == "get_angles":
            return arm_state(arm)
        if cmd == "stop":
            arm.stop()
            return {"ok": True}
        if cmd == "work_pose":
            arm.go_to_work_pose()
            return arm_state(arm)
        if cmd == "rest_pose":
            arm.go_to_rest_pose()
            return arm_state(arm)
        if cmd == "gripper_open":
            arm.set_gripper(True)
            return {"ok": True}
        if cmd == "gripper_close":
            arm.set_gripper(False)
            return {"ok": True}
        if cmd == "gripper_angle":
            arm.set_gripper_angle(float(data.get("angle")))
            return {"ok": True}
        if cmd == "base":
            if not base.available and not base.dry_run:
                raise ValueError("底盘不可用：未检测到 ROS 环境")
            base.set_speed(float(data.get("vx", 0.0)), float(data.get("wz", 0.0)))
            return {"ok": True}
        if cmd == "base_stop":
            base.stop()
            return {"ok": True}
        raise ValueError(f"未知指令: {cmd!r}")

    angles = parse_angles(data)
    print(f"收到指令，运动到: {angles}")
    arm.move(angles)
    return {"ok": True, "angles": angles}


def serve(port: int, arm: Arm, base: Base) -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", port))
    server.listen(1)
    print(f"机器人执行端已启动，监听 0.0.0.0:{port}，等待服务器连接...")

    while True:
        conn, addr = server.accept()
        print(f"服务器已连接: {addr}")
        try:
            buf = b""
            while True:
                chunk = conn.recv(1024)
                if not chunk:
                    break
                buf += chunk
                # 按换行符切分，最后一段可能是不完整的半条消息，留到下次
                *lines, buf = buf.split(b"\n")
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        reply = handle_line(line.decode("utf-8"), arm, base)
                    except Exception as exc:  # 单条指令出错不应断开连接
                        print(f"指令无效: {exc}")
                        reply = {"ok": False, "error": str(exc)}
                    conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
        except Exception as exc:
            print(f"连接断开: {exc}")
        finally:
            base.stop()  # 控制端断开时必须停车，避免小车失控乱跑
            conn.close()
            print("等待下一次连接...")


def main() -> None:
    parser = argparse.ArgumentParser(description="机器人执行端（TCP Server）")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="监听端口")
    parser.add_argument(
        "--speed", type=int, default=20, help="send_angles 的速度参数（0~100）"
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="不连接硬件/ROS，仅打印收到的指令"
    )
    parser.add_argument("--camera-port", type=int, default=DEFAULT_CAMERA_PORT)
    parser.add_argument(
        "--wrist-camera",
        default="/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._USB_2.0_Camera_SN0001-video-index0",
        help="夹爪末端 StickV 视频设备",
    )
    parser.add_argument(
        "--front-camera",
        default="/dev/v4l/by-id/usb-Sonix_Technology_Co.__Ltd._Astra_Pro_HD_Camera-video-index0",
        help="车头 Astra Pro RGB 视频设备",
    )
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument("--camera-fps", type=int, default=12)
    parser.add_argument("--no-cameras", action="store_true", help="不启动摄像头服务")
    args = parser.parse_args()

    arm = Arm(args.dry_run, args.speed)
    base = Base(args.dry_run)
    camera_server = None
    if not args.no_cameras and not args.dry_run:
        camera_server = start_camera_server(
            args.camera_port, args.wrist_camera, args.front_camera,
            args.camera_width, args.camera_height, args.camera_fps,
        )
    try:
        serve(args.port, arm, base)
    except KeyboardInterrupt:
        print("\n执行端已退出")
    finally:
        base.stop()
        if camera_server is not None:
            camera_server.shutdown()
            camera_server.server_close()


if __name__ == "__main__":
    main()
