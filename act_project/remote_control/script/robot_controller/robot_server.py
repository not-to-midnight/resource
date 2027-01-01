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
from pathlib import Path
from uuid import uuid4
from typing import List, Optional

DEFAULT_PORT = 8888
DEFAULT_CAMERA_PORT = 8889
JOINT_COUNT = 6

# 工作/初始姿态与安全折叠姿态（用户实测的 6 关节角，单位：度）
WORK_ANGLES = [0.52, -0.26, -0.08, -1.23, -0.35, 45]
REST_ANGLES = [-80.77, -137.28, 150.02, 47.19, -138.42, -20.47]
# 夹爪按官方接口约定取值 0~100：100 完全张开，0 完全夹紧。
# 官方示例同样用 set_gripper_state(0) 张开、set_gripper_state(1) 夹紧，方向一致。
GRIPPER_OPEN_VALUE = 100
GRIPPER_CLOSE_VALUE = 0
GRIPPER_SPEED = 50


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

    def close_serial(self) -> None:
        self._get_serial_connection().close()

    def open_serial(self) -> None:
        self._get_serial_connection().open()

    def _get_serial_connection(self):
        # 旧版 MyCobot 未公开 open/close，但使用同一个 pySerial 对象。
        for CONNECTION in (self.mc, getattr(self.mc, "_serial_port", None)):
            if callable(getattr(CONNECTION, "open", None)) and callable(getattr(CONNECTION, "close", None)):
                return CONNECTION
        raise RuntimeError("当前 pymycobot 未提供可关闭并恢复的串口接口，未启动抓取")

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

        官方接口 set_gripper_value 取值 0~100：100 全开，0 全闭。
        卸力状态下舵机没力，先重新上电再动作。
        """
        if not self._work_enabled:
            raise RuntimeError("机械臂未处于工作状态，请先按 1")
        self._gripper_enabled = True
        VALUE = GRIPPER_OPEN_VALUE if opening else GRIPPER_CLOSE_VALUE
        if self.dry_run:
            self._dry_gripper_value = VALUE
            print(f"[dry-run] set_gripper_value({VALUE}, {GRIPPER_SPEED})")
            return
        self.mc.set_gripper_value(VALUE, GRIPPER_SPEED)

    def set_gripper_opening(self, opening: float) -> None:
        """按张开度调整夹爪：0 全闭，100 全开。"""
        if not self._work_enabled:
            raise RuntimeError("机械臂未处于工作状态，请先按 1")
        if not GRIPPER_CLOSE_VALUE <= opening <= GRIPPER_OPEN_VALUE:
            raise ValueError(
                f"夹爪张开度必须在 {GRIPPER_CLOSE_VALUE}~{GRIPPER_OPEN_VALUE}"
            )
        VALUE = round(opening)
        self._gripper_enabled = True
        if self.dry_run:
            self._dry_gripper_value = VALUE
            print(f"[dry-run] set_gripper_value({VALUE}, {GRIPPER_SPEED})")
            return
        self.mc.set_gripper_value(VALUE, GRIPPER_SPEED)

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
        self._paused = False

    def set_paused(self, paused: bool) -> None:
        with self._condition:
            self._paused = paused
            THREAD = self._thread
            if paused and self._capture is not None:
                self._capture.terminate()
            self._condition.notify_all()
        if paused and THREAD is not None:
            THREAD.join(timeout=4)
            if THREAD.is_alive():
                raise RuntimeError(f"{self.name}未能释放，未启动抓取")

    def acquire(self) -> None:
        with self._condition:
            if self._paused:
                raise RuntimeError("抓取脚本正在使用相机")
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
                lambda: self._paused or (self._frame is not None and self._frame is not previous) or self._error,
                timeout=timeout,
            )
            if self._paused:
                raise RuntimeError("抓取脚本正在使用相机")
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
            with self._condition:
                self._capture = process
            buffer = bytearray()
            while True:
                with self._condition:
                    if self._paused or self._clients == 0:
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
                    process.wait()
            with self._condition:
                self._capture = None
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
        try:
            camera.acquire()
        except RuntimeError as exc:
            self.send_error(503, str(exc))
            return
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


class GrabManager:
    # ---------- 生命周期 ----------
    def __init__(self, arm: Arm, base: Base, cameras: dict, output: Path, script: Path) -> None:
        self._arm, self._base, self._cameras, self._output = arm, base, cameras, output
        self._script = script
        self._process = None
        self._status = {"state": "idle"}
        self._serial_released = False

    def stop(self) -> None:
        if self._process is None:
            return
        self._terminate()
        self._finish("stopped")

    # ---------- Get ----------
    def get_status(self) -> dict:
        if self._process is not None and self._process.poll() is not None:
            CODE = self._process.returncode
            self._terminate()
            self._finish("finished" if CODE == 0 else "failed", exit_code=CODE)
        return dict(self._status)

    # ---------- 其他 ----------
    def start_job(self, episodes: int = 0, strategy: Optional[str] = None, record: bool = True,
                  strategies: Optional[List[str]] = None) -> dict:
        if self.get_status()["state"] == "running":
            raise RuntimeError("已有抓取任务在运行")
        if not self._arm._work_enabled:
            raise RuntimeError("请先进入工作状态")
        if strategy is None and (type(episodes) is not int or not 1 <= episodes <= 10000):
            raise ValueError("循环次数必须是 1～10000 的整数")
        if strategy is not None and strategy not in ("aruco", "color", "dnn"):
            raise ValueError("未知抓取模式")
        if type(record) is not bool:
            raise ValueError("录制开关必须是布尔值")
        if strategies is not None and (
            not isinstance(strategies, list) or not strategies
            or any(item not in ("aruco", "color", "dnn") for item in strategies)
        ):
            raise ValueError("循环抓取至少需要一种有效策略：aruco、color、dnn")
        OUTPUT = self._output / (time.strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8]) if record else None
        self._status = {"state": "running", "strategy": strategy, "episodes": episodes, "record": record, "output": str(OUTPUT) if OUTPUT else None}
        if self._arm.dry_run:
            self._status.update(state="finished", output=None, dry_run=True)
            return self.get_status()
        CMD = ["python2", "-u", str(self._script)]
        if strategy and not record:
            CMD += ["--grab-only", strategy]
        else:
            CMD += ["--episodes", str(1 if strategy else episodes)]
            CMD += ["--out", str(OUTPUT)] if record else ["--no-record"]
            if strategy:
                CMD += ["--strategies", strategy, "--no-place"]
            elif strategies is not None:
                CMD += ["--strategies", ",".join(strategies)]
        try:
            if not self._script.is_file():
                raise FileNotFoundError(f"找不到抓取脚本：{self._script}，请通过 --record-script 指定正确路径")
            self._base.stop()
            for CAMERA in self._cameras.values():
                CAMERA.set_paused(True)
            self._arm.close_serial()
            self._serial_released = True
            # Python 2 不能继承 Python 3 调试会话的标准库路径配置。
            CHILD_ENV = os.environ.copy()
            CHILD_ENV.pop("PYTHONHOME", None)
            CHILD_ENV.pop("PYTHONPATH", None)
            CHILD_ENV["ROBOT_GRAB_PARENT_PID"] = str(os.getpid())
            self._process = subprocess.Popen(CMD, env=CHILD_ENV, start_new_session=True)
        except Exception:
            self._finish("failed")
            raise
        return self.get_status()

    def _terminate(self) -> None:
        PROCESS = self._process
        try:
            os.killpg(PROCESS.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            PROCESS.wait(timeout=1)
        except subprocess.TimeoutExpired:
            pass
        try:
            os.killpg(PROCESS.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        PROCESS.wait(timeout=2)

    def _finish(self, state: str, **details) -> None:
        self._process = None
        self._status.update(state=state, **details)
        try:
            if self._serial_released:
                self._arm.open_serial()
                self._serial_released = False
                if state != "finished":
                    self._arm.stop()
        except Exception as exc:
            self._arm._work_enabled = False
            self._status.update(state="failed", error=f"恢复机械臂连接失败: {exc}")
            raise RuntimeError(self._status["error"]) from exc
        finally:
            for CAMERA in self._cameras.values():
                CAMERA.set_paused(False)


def handle_line(payload: str, arm: Arm, base: Base, grab: GrabManager) -> dict:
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
    STATUS = grab.get_status()
    RUNNING = STATUS["state"] == "running"
    if RUNNING and (not isinstance(data, dict) or data.get("cmd") not in ("get_angles", "stop", "base_stop")):
        raise RuntimeError("抓取任务正在运行，不能同时控制机器人")
    if isinstance(data, dict):
        cmd = data.get("cmd")
        if cmd == "get_angles":
            if RUNNING:
                return {"ok": True, "work_enabled": arm._work_enabled, "grab": STATUS}
            return {**arm_state(arm), "grab": STATUS}
        if cmd == "grab_record":
            return {"ok": True, "grab": grab.start_job(
                episodes=data.get("episodes"), record=data.get("record", True),
                strategies=data.get("strategies"),
            )}
        if cmd == "grab_manual":
            STRATEGY = data.get("strategy")
            if STRATEGY not in ("aruco", "color", "dnn"):
                raise ValueError("未知抓取模式")
            return {"ok": True, "grab": grab.start_job(strategy=STRATEGY, record=data.get("record", False))}
        if cmd == "stop":
            base.stop()
            if RUNNING:
                grab.stop()
            else:
                arm.stop()
            return {"ok": True, "grab": grab.get_status()}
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
            arm.set_gripper_opening(float(data.get("angle")))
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


def serve(port: int, arm: Arm, base: Base, grab: GrabManager) -> None:
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.bind(("0.0.0.0", port))
    server.listen(1)
    print(f"机器人执行端已启动，监听 0.0.0.0:{port}，等待服务器连接...")

    while True:
        conn, addr = server.accept()
        print(f"服务器已连接: {addr}")
        try:
            conn.settimeout(0.5)
            buf = b""
            while True:
                try:
                    chunk = conn.recv(1024)
                except socket.timeout:
                    # 在控制线程回收抓取进程，不依赖网页轮询，也不与串口指令并发。
                    grab.get_status()
                    continue
                if not chunk:
                    break
                buf += chunk
                # 按换行符切分，最后一段可能是不完整的半条消息，留到下次
                *lines, buf = buf.split(b"\n")
                for line in lines:
                    if not line.strip():
                        continue
                    try:
                        reply = handle_line(line.decode("utf-8"), arm, base, grab)
                    except Exception as exc:  # 单条指令出错不应断开连接
                        print(f"指令无效: {exc}")
                        reply = {"ok": False, "error": str(exc)}
                    conn.sendall((json.dumps(reply) + "\n").encode("utf-8"))
        except Exception as exc:
            print(f"连接断开: {exc}")
        finally:
            base.stop()  # 控制端断开时必须停车，避免小车失控乱跑
            try:
                grab.stop()
            except Exception as exc:
                print(f"断线后停止抓取失败: {exc}")
            finally:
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
    parser.add_argument("--record-output", type=Path, default=Path.home() / "work" / "newproj" / "real_grasp_records")
    parser.add_argument("--record-script", type=Path, default=Path(__file__).with_name("record_grab.py"),
                        help="抓取及录制脚本路径")
    args = parser.parse_args()

    arm = Arm(args.dry_run, args.speed)
    base = Base(args.dry_run)
    camera_server = None
    if not args.no_cameras and not args.dry_run:
        camera_server = start_camera_server(
            args.camera_port, args.wrist_camera, args.front_camera,
            args.camera_width, args.camera_height, args.camera_fps,
        )
    grab = GrabManager(
        arm, base, CameraHandler.cameras if camera_server else {},
        args.record_output.resolve(), args.record_script.resolve(),
    )
    def handle_shutdown(signum: int, _frame: object) -> None:
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, handle_shutdown)
    try:
        serve(args.port, arm, base, grab)
    except KeyboardInterrupt:
        print("\n执行端已退出")
    finally:
        try:
            grab.stop()
        finally:
            base.stop()
            if camera_server is not None:
                try:
                    for CAMERA in CameraHandler.cameras.values():
                        try:
                            CAMERA.set_paused(True)
                        except RuntimeError as exc:
                            print(f"退出时释放相机失败: {exc}")
                finally:
                    camera_server.shutdown()
                    camera_server.server_close()


if __name__ == "__main__":
    main()
