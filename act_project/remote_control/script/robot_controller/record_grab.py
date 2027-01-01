# -*- coding: utf-8 -*-
"""真机循环录制：随机选择一种抓取 -> 只录抓取 -> 不录制地放置。

设计说明：
  * 相机和串口在机器人上都是独占资源（另一个进程读会拿到空角度/打不开相机），
    所以采集必须在【同一个进程】里完成。
  * 抓取脚本的主循环只会在“识别”阶段调 FastVideoCapture.read()；运动/夹爪阶段
    不读。因此把采样钩子放在 FastVideoCapture 的后台读线程 _reader 上，
    仅在识别确认到竖直抬升完成之间保存画面。
  * 抓取脚本的 globals 用 exec 保留下来，超时可以把它的 done 置 True 让它自己退出。

记录格式（原始格式，后续可转 LeRobotDataset）：
  <out>/ep_0001/
      frames/000000.jpg ...   原始画面，保留相机实际分辨率
      states.jsonl           每张图对应一行：帧号、阶段、相对时间、关节角、夹爪反馈
      meta.json              格式版本、单位、帧数、流程结果、采样错误统计
  meta.json 只在录制收尾时发布；流程 ok 不等同于真实抓取成功。

用法（机器人上，python2）：
  python2 record_grab.py --episodes 10
  python2 record_grab.py --episodes 3 --strategies color
  python2 record_grab.py --dry-run          # 只测采样，不动机械臂
"""

from __future__ import print_function

import argparse
import ast
import json
import math
import os
import random
import sys
import threading
import time

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

# 现成抓取脚本所在目录（本文件可以放在任意位置，这里写死脚本目录）
DEFAULT_SCRIPTS_DIR = "/home/robuster/beetle_ai/scripts"
SCRIPTS_DIR = DEFAULT_SCRIPTS_DIR
# 抓取脚本里的 import basic / from GrabParams import ... 需要这个目录在 sys.path
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

# 抓取脚本（真正干活的是 *_grab_2.py；*_grab.py 只是启动守护线程的壳）
STRATEGIES = [
    ("aruco", "aruco_grab_2.py"),
    ("color", "color_grab_2.py"),
    ("dnn", "dnn_grab_2.py"),
]
PLACE_SCRIPT = "place_2.py"
# 抓取/放置脚本内部已含 cv2.imshow，靠 --debug '' 关掉窗口
SCRIPT_ARGS = ["--debug", ""]

DEFAULT_RECORD_ROOT = os.path.expanduser("~/work/newproj/real_grasp_records")
DEFAULT_REAL_DATASET_ROOT = "/data/lab416/robotdata/lerobot_real"
SAMPLE_FPS = 10.0          # 落盘帧率（相机本身更快，做节流）
EPISODE_TIMEOUT_S = 120.0  # 单条超时
LIFT_MM = 80.0
LIFT_SPEED = 15
LIFT_TIMEOUT_S = 6.0
LIFT_TOLERANCE_MM = 5.0


class EpisodeRecorder(object):
    """记录一条 episode：每帧一张 jpg + 一行状态。"""

    # ---------- 生命周期 ----------
    def __init__(self, root):
        self._root = root
        self._episode_dir = None
        self._frame_index = 0
        self._next_save_at = 0.0
        self._start_time = 0.0
        self._timeout_s = EPISODE_TIMEOUT_S
        self._lock = threading.Lock()
        self._serial_lock = threading.Lock()
        self._active = False
        self._lift_completed = False
        self._search_started_at = 0.0
        self._mc = None
        self._script_ns = None
        self._timed_out = False
        self._state_errors = 0
        self._write_error = None

    def begin(self, name):
        """开一条 episode，建目录。"""
        self._episode_dir = os.path.join(self._root, name)
        os.makedirs(os.path.join(self._episode_dir, "frames"))
        self._frame_index = 0
        self._next_save_at = 0.0
        self._search_started_at = self._start_time = time.time()
        self._active = name == "dryrun"
        self._lift_completed = False
        self._timed_out = False
        self._state_errors = 0
        self._write_error = None
        self._image_shape = None

    def end(self, meta, ok, reason):
        with self._lock:
            EPISODE_DIR = self._episode_dir
            self._episode_dir = None
            self._script_ns = None
            if self._write_error:
                ok, reason = False, self._write_error
            elif not self._frame_index:
                ok, reason = False, reason or "没有录到画面"
            meta.update({
                "schema_version": 1,
                "started_at": self._start_time,
                "finished_at": time.time(),
                "ok": ok,
                "grasp_success": None,
                "frames": self._frame_index,
                "state_error_frames": self._state_errors,
                "reason": reason,
                "target_fps": SAMPLE_FPS,
                "image_shape_hwc": self._image_shape,
                "time_unit": "seconds",
                "angles_unit": "degrees",
                "gripper_unit": "opening_0_100",
            })
            TEMP_META = os.path.join(EPISODE_DIR, "meta.json.tmp")
            with open(TEMP_META, "w") as f:
                json.dump(meta, f, ensure_ascii=True, indent=2, allow_nan=False)
            os.rename(TEMP_META, os.path.join(EPISODE_DIR, "meta.json"))
            return ok, reason

    # ---------- 其他 ----------
    def start_grasp(self, mc):
        with self._lock:
            if self._timed_out or self._active or self._lift_completed:
                raise RuntimeError("录制窗口异常，不能开始抓取")
            self._mc = mc
            self._start_time = time.time()
            self._active = True

    def lift_and_stop(self, mc):
        """夹紧后保持 XY 和姿态，用直线模式抬升，由反馈确认终点。"""
        def read_coords():
            VALUES = mc.get_coords()
            if VALUES is None or len(VALUES) != 6:
                return None
            COORDS = [float(value) for value in VALUES]
            return COORDS if all(not (math.isnan(v) or math.isinf(v)) for v in COORDS) else None

        START = read_coords()
        if START is None or self._timed_out or self._write_error:
            raise RuntimeError("无有效抓取位姿或录制已失败，取消抬升")
        TARGET = list(START)
        TARGET[2] += LIFT_MM
        mc.send_coords(TARGET, LIFT_SPEED, 1)
        DEADLINE = time.time() + LIFT_TIMEOUT_S
        while time.time() < DEADLINE and not self._timed_out and not self._write_error:
            time.sleep(0.1)
            COORDS = read_coords()
            if COORDS is not None and all(abs(COORDS[i] - TARGET[i]) <= LIFT_TOLERANCE_MM for i in range(3)):
                with self._lock:
                    self._active = False
                    self._lift_completed = True
                return
        mc.stop()
        raise RuntimeError("未确认到达竖直抬升目标，已停止抓取")

    def bind_script(self, user_ns):
        """绑定当前抓取脚本的 globals，超时可置其 done 让它退出。"""
        self._script_ns = user_ns

    def _get_mc(self, phase):
        if phase != "dry_run":
            return self._mc
        if self._mc is None:
            from pymycobot.mycobot import MyCobot

            self._mc = MyCobot("/dev/arm", 115200)
        return self._mc

    def on_frame(self, frame, phase="grab"):
        """收到一帧：超时检查 + 节流落盘 + 抄状态。由读线程调用。"""
        with self._lock:
            if self._episode_dir is None:
                return
            if self._lift_completed:
                return
            if time.time() - self._search_started_at > self._timeout_s:
                self._timed_out = True
                if self._script_ns is not None:
                    self._script_ns["done"] = True
                raise RuntimeError("录制超时 (%s 秒)" % self._timeout_s)
            if not self._active:
                return
            now = time.time()
            if now < self._next_save_at:
                return
            self._next_save_at = now + 1.0 / SAMPLE_FPS

            import cv2

            PATH = os.path.join(self._episode_dir, "frames", "%06d.jpg" % self._frame_index)
            STATE = {"frame": self._frame_index, "phase": phase,
                     "t": round(now - self._start_time, 4), "angles": None,
                     "gripper": None}
            STATE_START = time.time()
            try:
                MC = self._get_mc(phase)
                ANGLES = [float(a) for a in MC.get_angles()]
                if len(ANGLES) != 6 or not all(not (math.isnan(a) or math.isinf(a)) for a in ANGLES):
                    raise ValueError("关节反馈不是六个有限数值")
                STATE["angles"] = ANGLES
                GRIP = int(MC.get_gripper_value())
                if not 0 <= GRIP <= 100:
                    raise ValueError("夹爪反馈超出 0~100: %s" % GRIP)
                STATE["gripper"] = GRIP
            except Exception as exc:
                STATE["state_error"] = repr(exc)
            STATE["state_t_start"] = round(STATE_START - self._start_time, 4)
            STATE["state_t_end"] = round(time.time() - self._start_time, 4)

            try:
                SHAPE = tuple(frame.shape)
                if self._image_shape is not None and SHAPE != self._image_shape:
                    raise ValueError("一条录制内相机分辨率发生变化")
                if not cv2.imwrite(PATH, frame):
                    raise IOError("JPEG 写入失败: %s" % PATH)
                with open(os.path.join(self._episode_dir, "states.jsonl"), "a") as f:
                    f.write(json.dumps(STATE, allow_nan=False) + "\n")
            except Exception as exc:
                self._write_error = repr(exc)
                if self._script_ns is not None:
                    self._script_ns["done"] = True
                raise RuntimeError(self._write_error)

            self._image_shape = SHAPE
            self._state_errors += int("state_error" in STATE)
            self._frame_index += 1


RECORDER = EpisodeRecorder(DEFAULT_RECORD_ROOT)


class _FastCapturePatch(object):
    """替换 FastVideoCapture._reader：每帧抄一份给 recorder。

    原始 _reader:
        while not self.done:
            ret, frame = self.cap.read()
            if not ret: break
            while not self.q.empty(): self.q.get_nowait()
            self.q.put(frame)
    """

    def __init__(self, recorder):
        self._recorder = recorder
        self._original = None

    def install(self):
        from VideoCapture import FastVideoCapture

        self._original = FastVideoCapture._reader
        RECORDER_REF = self._recorder

        def patched_reader(cap_self):
            while not cap_self.done:
                ret, frame = cap_self.cap.read()
                if not ret:
                    break
                while not cap_self.q.empty():
                    try:
                        cap_self.q.get_nowait()
                    except Exception:
                        break
                cap_self.q.put(frame)
                try:
                    RECORDER_REF.on_frame(frame)
                except RuntimeError:
                    # 超时：主循环会因 done=True 退出
                    cap_self.done = True
                    break

        FastVideoCapture._reader = patched_reader

    def uninstall(self):
        if self._original is None:
            return
        from VideoCapture import FastVideoCapture

        FastVideoCapture._reader = self._original


def compile_recorded_grab(source, script):
    """挂接已核对的厂商抓取流程；结构不符时在上电前拒绝运行。"""
    TREE = ast.parse(source, script)
    CLASSES = [node for node in TREE.body if isinstance(node, ast.ClassDef) and node.name == "Detect_marker"]
    if len(CLASSES) != 1:
        raise RuntimeError("厂商抓取类已变更，无法定位录制点")
    METHODS = {node.name: node for node in CLASSES[0].body if isinstance(node, ast.FunctionDef)}
    INIT, MOVE = METHODS.get("__init__"), METHODS.get("move")
    if INIT is None or MOVE is None:
        raise RuntimeError("厂商抓取方法已变更，无法定位录制点")

    def matches(node, text):
        return ast.dump(node) == ast.dump(ast.parse(text).body[0])

    SERIAL = [i for i, node in enumerate(INIT.body) if matches(node, "self.mc = MyCobot(grabParams.usb_dev, grabParams.baudrate)")]
    CLOSE = [i for i, node in enumerate(MOVE.body) if matches(node, "basic.grap(True)")]
    RESET = [i for i, node in enumerate(MOVE.body) if matches(node, "self.mc.send_angles(angles, 30)")]
    if len(SERIAL) != 1 or len(CLOSE) != 1 or len(RESET) != 1 or CLOSE[0] >= RESET[0]:
        raise RuntimeError("厂商串口或夹取流程已变更，无法安全挂接录制")
    INIT.body[SERIAL[0]] = ast.copy_location(ast.parse("self.mc = _recording_serial(basic.mc)").body[0], INIT.body[SERIAL[0]])
    MOVE.body.insert(CLOSE[0] + 1, ast.copy_location(ast.parse("_recorder.lift_and_stop(self.mc)").body[0], MOVE.body[CLOSE[0]]))
    # move() 只在检测结果被接受时调用，搜索阶段不录制。
    MOVE.body.insert(0, ast.copy_location(ast.parse("_recorder.start_grasp(self.mc)").body[0], MOVE.body[0]))
    return compile(ast.fix_missing_locations(TREE), script, "exec")


def run_script(script_name, recorder=None):
    """在本进程内 exec 一个抓取/放置脚本，返回它的 globals。

    用 exec 而不是 runpy，是为了把脚本 globals 留下来（超时可改 done）。
    """
    SCRIPT = os.path.join(SCRIPTS_DIR, script_name)
    if not os.path.isfile(SCRIPT):
        raise IOError("脚本不存在: %s" % SCRIPT)

    from VideoCapture import FastVideoCapture

    with open(SCRIPT, "rb") as source_file:
        SOURCE = source_file.read()
    USER_NS = {"__name__": "__main__", "__file__": SCRIPT}
    CODE = compile(SOURCE, SCRIPT, "exec") if recorder is None else compile_recorded_grab(SOURCE, SCRIPT)
    SERIAL_PATCHES = []

    def recording_serial(mc):
        ORIGINAL = mc._mesg

        def locked_message(*args, **kwargs):
            with recorder._serial_lock:
                return ORIGINAL(*args, **kwargs)

        mc._mesg = locked_message
        SERIAL_PATCHES.append((mc, ORIGINAL))
        return mc

    if recorder is not None:
        USER_NS.update(_recorder=recorder, _recording_serial=recording_serial)
    SAVED_ARGV = list(sys.argv)
    ORIGINAL_INIT = FastVideoCapture.__init__
    CAPTURES = []

    def tracked_init(capture, *args, **kwargs):
        CAPTURES.append(capture)
        ORIGINAL_INIT(capture, *args, **kwargs)
        if not capture.cap.isOpened():
            raise RuntimeError("抓取脚本无法打开相机：%s" % SCRIPT)

    FastVideoCapture.__init__ = tracked_init
    try:
        sys.argv = [SCRIPT] + SCRIPT_ARGS
        if recorder is not None:
            recorder.bind_script(USER_NS)
        exec(CODE, USER_NS)
    finally:
        FastVideoCapture.__init__ = ORIGINAL_INIT
        sys.argv = SAVED_ARGV
        try:
            for CAPTURE in CAPTURES:
                CAPTURE.done = True
            for CAPTURE in CAPTURES:
                # 厂商 close() 只置 done，需等读线程退出后释放 OpenCV 句柄。
                THREAD = getattr(CAPTURE, "t", None)
                if THREAD is not None and THREAD.ident is not None:
                    THREAD.join(4.0)
                    if THREAD.is_alive():
                        raise RuntimeError("相机读帧线程未退出，已中止本批抓取")
                DEVICE = getattr(CAPTURE, "cap", None)
                if DEVICE is not None:
                    DEVICE.release()
        finally:
            for DEVICE, ORIGINAL in SERIAL_PATCHES:
                DEVICE._mesg = ORIGINAL
            if recorder is not None:
                recorder.bind_script(None)
    return USER_NS


def record_one(strategy, script_name, recorder, place=True):
    """只录抓取；录制关闭后执行放置。"""
    NAME = "ep_%04d" % record_one.counter
    record_one.counter += 1
    recorder.begin(NAME)

    META = {"strategy": strategy, "script": script_name, "name": NAME}
    ok, reason = False, "抓取被中断"
    try:
        run_script(script_name, recorder)
        ok = recorder._lift_completed and not recorder._timed_out
        reason = "" if ok else ("录制超时" if recorder._timed_out else "未完成识别和竖直抬升")
    except Exception as EXC:
        reason = str(EXC) or type(EXC).__name__
    finally:
        result = recorder.end(META, ok, reason)

    if place and result[0]:
        run_script(PLACE_SCRIPT)
    return result


record_one.counter = 1


def dry_run(root, seconds):
    """只测采样链路：开相机读一段时间，落盘帧和状态，不动机械臂。"""
    from VideoCapture import FastVideoCapture

    RECORDER._root = root
    RECORDER.begin("dryrun")
    CAP = FastVideoCapture(2)
    T0 = time.time()
    while time.time() - T0 < seconds:
        FRAME = CAP.read()
        RECORDER.on_frame(FRAME, phase="dry_run")
        time.sleep(0.01)
    CAP.close()
    OK, REASON = RECORDER.end({"name": "dryrun", "strategy": None}, True, "")
    print("dryrun: ok=%s frames=%s %s" % (OK, RECORDER._frame_index, REASON))


def export_lerobot(raw_root, dataset_root):
    """在服务器的 Python 3 环境中将完整抓取记录转成 LeRobot v3。"""
    from glob import glob

    import cv2
    import numpy as np
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    FPS = int(SAMPLE_FPS)
    WIDTH, HEIGHT = 640, 480
    EPISODES = []
    for META_PATH in sorted(glob(os.path.join(raw_root, "ep_*", "meta.json"))):
        EP_DIR = os.path.dirname(META_PATH)
        with open(META_PATH) as f:
            META = json.load(f)
        if not META.get("ok") or META.get("grasp_success") is False:
            print("跳过 %s：抓取未完成或标记失败" % EP_DIR)
            continue
        try:
            if META.get("schema_version") != 1 or META.get("angles_unit") != "degrees" or META.get("gripper_unit") != "opening_0_100" or META.get("time_unit") != "seconds":
                raise ValueError("录制版本或单位不匹配")
            with open(os.path.join(EP_DIR, "states.jsonl")) as f:
                ROWS = [json.loads(line) for line in f]
            if len(ROWS) != META["frames"]:
                raise ValueError("状态行数与元数据不符")
            GRAB = [row for row in ROWS if row["phase"] == "grab"]
            TIMES = np.asarray([row["t"] for row in GRAB], dtype=float)
            if len(TIMES) < 2 or not np.isfinite(TIMES).all() or np.any(np.diff(TIMES) <= 0):
                raise ValueError("抓取帧不足或时间戳不递增")
            if np.any(np.diff(TIMES) > 2.0 / FPS):
                raise ValueError("相邻抓取帧间隔超过两个采样周期")
            STATES = np.asarray([row["angles"] + [row["gripper"]] for row in GRAB], dtype=np.float32)
            if STATES.shape != (len(GRAB), 7) or not np.isfinite(STATES).all() or np.any((STATES[:, 6] < 0) | (STATES[:, 6] > 100)):
                raise ValueError("关节或夹爪反馈无效")
            STATES[:, :6] = np.deg2rad(STATES[:, :6])
            STATES[:, 6] /= 100.0
            GRID = TIMES[0] + np.arange(int(np.floor((TIMES[-1] - TIMES[0]) * FPS + 1e-8)) + 1) / FPS
            if len(GRID) < 2:
                raise ValueError("抓取时长不足一个采样周期")
            RIGHT = np.searchsorted(TIMES, GRID).clip(1, len(TIMES) - 1)
            LEFT = RIGHT - 1
            NEAREST = np.where(GRID - TIMES[LEFT] <= TIMES[RIGHT] - GRID, LEFT, RIGHT)
            PATHS = [os.path.join(EP_DIR, "frames", "%06d.jpg" % row["frame"]) for row in GRAB]
            if any(not os.path.isfile(path) for path in PATHS):
                raise ValueError("缺少抓取图像")
        except (KeyError, TypeError, ValueError, IOError) as EXC:
            print("跳过 %s：%s" % (EP_DIR, EXC))
            continue
        EPISODES.append((PATHS, NEAREST, STATES))
    if not EPISODES:
        raise ValueError("没有可转换的抓取记录：%s" % raw_root)

    # 默认目标可预留为空目录；LeRobot 首次创建要求该目录尚不存在。
    if dataset_root == DEFAULT_REAL_DATASET_ROOT and os.path.isdir(dataset_root):
        if os.listdir(dataset_root):
            raise FileExistsError("真机数据集目录已有内容，不会覆盖：%s" % dataset_root)
        os.rmdir(dataset_root)
    DATASET = LeRobotDataset.create(
        repo_id="local/real_grasp", root=dataset_root, fps=FPS, use_videos=False,
        features={
            "observation.images.wrist": {"dtype": "image", "shape": (3, HEIGHT, WIDTH),
                                         "names": ["channels", "height", "width"]},
            "observation.state": {"dtype": "float32", "shape": (7,), "names": None},
            "action": {"dtype": "float32", "shape": (7,), "names": None},
        },
    )
    try:
        for PATHS, NEAREST, STATES in EPISODES:
            for CURRENT, NEXT in zip(NEAREST[:-1], NEAREST[1:]):
                PATH = PATHS[CURRENT]
                IMAGE = cv2.imread(PATH)
                if IMAGE is None:
                    raise IOError("无法解码图像：%s" % PATH)
                RGB = cv2.cvtColor(cv2.resize(IMAGE, (WIDTH, HEIGHT)), cv2.COLOR_BGR2RGB)
                DATASET.add_frame({"observation.images.wrist": RGB,
                                   "observation.state": STATES[CURRENT],
                                   "action": STATES[NEXT], "task": "grasp the cube"})
            DATASET.save_episode()
    finally:
        DATASET.finalize()
    print("已导出 %d 条抓取到 %s" % (len(EPISODES), dataset_root))


def main():
    PARSER = argparse.ArgumentParser()
    PARSER.add_argument("--episodes", type=int, default=5)
    PARSER.add_argument("--out", default=DEFAULT_RECORD_ROOT)
    PARSER.add_argument("--strategies", default="",
                        help="逗号分隔；空=三种随机")
    PARSER.add_argument("--timeout", type=float, default=EPISODE_TIMEOUT_S,
                        help="单条录制超时（秒）")
    PARSER.add_argument("--dry-run", action="store_true")
    PARSER.add_argument("--export-lerobot", nargs="?", metavar="DATASET_ROOT",
                        const=DEFAULT_REAL_DATASET_ROOT,
                        help="在服务器用 Python 3 导出 --out 指定的原始记录，默认目标为 %s" % DEFAULT_REAL_DATASET_ROOT)
    PARSER.add_argument("--grab-only", choices=[KEY for KEY, _ in STRATEGIES],
                        help="手动执行一次指定抓取，不录制、不放置")
    PARSER.add_argument("--no-record", action="store_true", help="循环抓取和放置，但不保存记录")
    PARSER.add_argument("--no-place", action="store_true", help="抓取后不自动放置")
    ARGS = PARSER.parse_args()

    if ARGS.grab_only:
        if ARGS.export_lerobot or ARGS.dry_run:
            PARSER.error("--grab-only 不能和导出或试录同时使用")
        run_script(dict(STRATEGIES)[ARGS.grab_only])
        return

    if ARGS.export_lerobot:
        if sys.version_info[0] < 3 or ARGS.dry_run:
            PARSER.error("--export-lerobot 需要 Python 3，不能与 --dry-run 同用")
        export_lerobot(ARGS.out, ARGS.export_lerobot)
        return
    if ARGS.episodes < 1:
        PARSER.error("--episodes 必须大于 0")

    if not ARGS.no_record:
        RECORDER._root = ARGS.out
        RECORDER._timeout_s = ARGS.timeout
        if not os.path.isdir(ARGS.out):
            os.makedirs(ARGS.out)

    if ARGS.dry_run:
        if ARGS.no_record:
            PARSER.error("--dry-run 不能与 --no-record 同用")
        dry_run(ARGS.out, 3.0)
        return

    PATCH = None if ARGS.no_record else _FastCapturePatch(RECORDER)
    if PATCH is not None:
        PATCH.install()
    try:
        for i in range(ARGS.episodes):
            if ARGS.strategies:
                ALLOWED = [s.strip() for s in ARGS.strategies.split(",") if s.strip()]
                STRATEGY = random.choice([s[0] for s in STRATEGIES if s[0] in ALLOWED])
                SCRIPT = dict(STRATEGIES)[STRATEGY]
            else:
                STRATEGY, SCRIPT = random.choice(STRATEGIES)
            print("\n=== [%d/%d] %s (%s) ===" % (i + 1, ARGS.episodes, STRATEGY, SCRIPT))
            if ARGS.no_record:
                run_script(SCRIPT)
                if not ARGS.no_place:
                    run_script(PLACE_SCRIPT)
            else:
                OK, REASON = record_one(STRATEGY, SCRIPT, RECORDER, place=not ARGS.no_place)
                print("结果: ok=%s %s" % (OK, REASON))
                if not OK:
                    raise SystemExit(1)
    finally:
        if PATCH is not None:
            PATCH.uninstall()


def bind_to_robot_server():
    """执行端被强制停止时，让 Linux 同时回收抓取进程及其设备句柄。"""
    PARENT_PID = os.environ.pop("ROBOT_GRAB_PARENT_PID", None)
    if PARENT_PID is None:
        return

    import ctypes
    import signal

    PR_SET_PDEATHSIG = 1
    LIBC = ctypes.CDLL(None, use_errno=True)
    if LIBC.prctl(PR_SET_PDEATHSIG, signal.SIGKILL, 0, 0, 0) != 0:
        ERRNO = ctypes.get_errno()
        raise OSError(ERRNO, os.strerror(ERRNO))
    # 执行端可能在子进程设置退出信号之前就已退出。
    if os.getppid() != int(PARENT_PID):
        raise SystemExit("车机执行端已退出，取消抓取")


if __name__ == "__main__":
    bind_to_robot_server()
    main()
