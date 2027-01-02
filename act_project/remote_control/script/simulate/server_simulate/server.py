import json
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler
from pathlib import Path

import numpy as np

from function.LogicSystem import LogicSystem

from brain_controller.brain.brainConfig import ROBOT_MODE
from brain_controller.brain.brainControll import BrainController
from simulate import config
from simulate.arm_simulate.arm_actor import ArmActor
from simulate.arm_simulate.arm_manager import ArmSimulateManager
from simulate.arm_simulate.motion.ik import rpy_to_matrix
from simulate.cube_simulate.cube_simulate_manager import CubeSimulateManager
from simulate.fixed_simulate.fixed_grasp_manager import FixedGraspSimulateManager
from simulate.grasp_simulate.grasp_simulate_manager import GraspSimulateManager
from simulate.monitor_simulate.monitor_simulate_manager import MonitorSimulateManager


class StreamHandler(BaseHTTPRequestHandler):
    actor: ArmActor = None

    # ---------- 生命周期 ----------
    # BaseHTTPRequestHandler 由 ThreadingHTTPServer 实例化，无需自定义 __init__。

    # ---------- 其他 ----------
    def do_GET(self) -> None:
        path = urllib.parse.urlparse(self.path).path.rstrip("/")
        if path.endswith("/stream_cam"):
            self._stream("wrist")
        elif path.endswith("/stream_chase"):
            self._stream("chase")
        elif path.endswith("/stream"):
            self._stream("main")
        elif path.endswith("/records/list"):
            self._list_records()
        elif path.endswith("/records/datasets"):
            self._list_datasets()
        elif path.endswith("/models"):
            self._list_models()
        elif path.startswith("/records/") and path.endswith("/export"):
            record_id = path[len("/records/"):-len("/export")]
            self._export_record(record_id)
        elif path.startswith("/records/") and path.endswith("/path"):
            record_id = path[len("/records/"):-len("/path")]
            self._record_path(record_id)
        elif path.startswith("/records/") and path.endswith("/inspect"):
            record_id = path[len("/records/"):-len("/inspect")]
            self._inspect_record(record_id)
        elif path.endswith("/fixed/prepare"):
            self._fixed_prepare()
        elif path.endswith("/fixed/state"):
            self._fixed_state()
        elif path.endswith("/cube/random"):
            self._randomize_cube()
        elif path.endswith("/cube/state"):
            self._get_cube_state()
        elif path.endswith("/loop/start"):
            self._loop_start()
        elif path.endswith("/loop/stop"):
            self._loop_stop()
        elif path.endswith("/camera/set"):
            self._set_camera()
        elif path.endswith("/camera"):
            self._get_camera()
        elif path.endswith("/config"):
            self._get_config()
        elif path.endswith("/brain/state"):
            self._brain_state()
        elif path.endswith("/brain/start"):
            self._brain_start()
        elif path.endswith("/brain/stop"):
            self._brain_stop()
        elif path.endswith("/brain/reset"):
            self._brain_reset()
        elif path.endswith("/brain/skills"):
            self._brain_skills()
        elif path.endswith("/brain/skill"):
            self._brain_skill()
        elif path.endswith("/policy/grasp"):
            self._policy_grasp()
        elif path.endswith("/state"):
            self._get_arm_state()
        elif path.endswith("/reset"):
            self._reset()
        elif path.endswith("/set"):
            self._set_joints()
        elif path.endswith("/move"):
            self._move_to_pose()
        elif path.endswith("/favicon.ico"):
            self.send_response(204)
            self.end_headers()
        else:
            self._index()

    def do_POST(self) -> None:
        path = urllib.parse.urlparse(self.path).path.rstrip("/")
        if path.endswith("/records/import"):
            self._import_record()
        elif path.startswith("/records/") and path.endswith("/replay"):
            record_id = path[len("/records/"):-len("/replay")]
            self._replay_record(record_id)
        else:
            self.send_response(404)
            self.end_headers()

    def _index(self) -> None:
        html = Path(__file__).with_name("index.html").read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(html)))
        self.end_headers()
        self.wfile.write(html)

    def _send_json(self, payload: dict, status: int = 200) -> None:
        body = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _brain_state(self) -> None:
        BRAIN = LogicSystem.getInstance().get(BrainController)
        self._send_json({
            "ok": True,
            "state": BRAIN.state_name,
            "goal": BRAIN.goal,
            "last_error": BRAIN.last_error,
            "history": BRAIN.history,
            "skills": BRAIN.skills,
            "llm_ready": BRAIN.llm_ready,
            "use_images": BRAIN.use_images,
            "mode": ROBOT_MODE,
        })

    def _brain_start(self) -> None:
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        goal = query.get("goal", [""])[0].strip()
        USE_IMAGES = query.get("images", ["1"])[0] not in ("0", "false", "False")
        if not goal:
            self._send_json({"ok": False, "reason": "goal 不能为空"}, 400)
            return
        try:
            self._send_json(LogicSystem.getInstance().get(BrainController).start_task(goal, use_images=USE_IMAGES))
        except RuntimeError as e:
            self._send_json({"ok": False, "reason": str(e)}, 400)

    def _brain_stop(self) -> None:
        self._send_json(LogicSystem.getInstance().get(BrainController).stop())

    def _brain_reset(self) -> None:
        try:
            self._send_json(LogicSystem.getInstance().get(BrainController).reset())
        except RuntimeError as e:
            self._send_json({"ok": False, "reason": str(e)}, 400)

    def _brain_skills(self) -> None:
        BRAIN = LogicSystem.getInstance().get(BrainController)
        self._send_json({"ok": True, "skills": BRAIN.skill_specs()})

    def _brain_skill(self) -> None:
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        name = query.get("name", [""])[0].strip()
        raw = query.get("args", ["{}"])[0]
        if not name:
            self._send_json({"ok": False, "reason": "name 不能为空"}, 400)
            return
        try:
            args = json.loads(raw or "{}")
        except json.JSONDecodeError as e:
            self._send_json({"ok": False, "reason": f"args 不是合法 JSON: {e}"}, 400)
            return
        if not isinstance(args, dict):
            self._send_json({"ok": False, "reason": "args 必须是 JSON 对象"}, 400)
            return
        self._send_json(LogicSystem.getInstance().get(BrainController).run_skill(name, args))

    def _stream(self, kind: str = "main") -> None:
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        try:
            while True:
                jpg = self.actor.get_frame(kind)
                if not jpg:
                    time.sleep(0.05)
                    continue
                self.wfile.write(b"--frame\r\n")
                self.wfile.write(b"Content-Type: image/jpeg\r\n")
                self.wfile.write(b"Content-Length: " + str(len(jpg)).encode() + b"\r\n\r\n")
                self.wfile.write(jpg + b"\r\n")
                time.sleep(1.0 / config.FPS)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _fixed_state(self) -> None:
        self._send_json(LogicSystem.getInstance().get(FixedGraspSimulateManager).get_state())

    def _fixed_prepare(self) -> None:
        """随机方块到固定点附近并把机械臂移到固定悬停位（页面按钮，同步执行）。"""
        RESULT = LogicSystem.getInstance().get(FixedGraspSimulateManager).prepare()
        self._send_json(RESULT, 200 if RESULT.get("ok") else 400)

    def _randomize_cube(self) -> None:
        state = LogicSystem.getInstance().get(CubeSimulateManager).randomize_cube()
        body = json.dumps({"ok": True, **state}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _get_cube_state(self) -> None:
        state = LogicSystem.getInstance().get(CubeSimulateManager).get_cube_state()
        body = json.dumps({"ok": True, **state}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _loop_start(self) -> None:
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        try:
            count = int(query.get("count", ["10"])[0])
        except ValueError:
            count = 10
        record = query.get("record", ["0"])[0] != "0"
        result = LogicSystem.getInstance().get(GraspSimulateManager).start_loop(count, record)
        body = json.dumps(result).encode()
        self.send_response(200 if result.get("ok") else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _loop_stop(self) -> None:
        body = json.dumps(LogicSystem.getInstance().get(GraspSimulateManager).stop_loop()).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _policy_grasp(self) -> None:
        """ACT 抓取启动；model 取 config.POLICY_MODELS 的枚举名，checkpoint 可直接传路径覆盖。"""
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        model_key = query.get("model", [""])[0].strip()
        checkpoint = query.get("checkpoint", [""])[0].strip() or config.POLICY_MODELS.get(model_key)
        if not checkpoint:
            self._send_json({"ok": False, "reason": f"未知模型：{model_key or '(未指定)'}"}, 400)
            return
        record = query.get("record", ["0"])[0] != "0"
        result = LogicSystem.getInstance().get(GraspSimulateManager).grasp_with_policy(
            record=record,
            checkpoint=checkpoint,
        )
        result["model"] = model_key or "custom"
        body = json.dumps(result, ensure_ascii=False).encode()
        self.send_response(200 if result.get("ok") else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _get_config(self) -> None:
        body = json.dumps({
            "arm": {
                "angles_deg": config.ARM_INITIAL_ANGLES_DEG,
                "gripper_mm": config.ARM_INITIAL_GRIPPER_MM,
            },
            "ik": {
                "pos": config.IK_INITIAL_POS,
                "gripper_mm": config.IK_INITIAL_GRIPPER_MM,
                "rpy_deg": config.IK_INITIAL_RPY_DEG,
            },
            "camera": {
                "pos": config.WRIST_CAM_POS,
                "fovy": config.WRIST_CAM_FOVY_DEG,
            },
        }).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _get_camera(self) -> None:
        pos, fovy = self.actor.get_wrist_cam()
        body = json.dumps({"ok": True, "pos": pos, "fovy": fovy}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _set_camera(self) -> None:
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        cur_pos, cur_fovy = self.actor.get_wrist_cam()
        status = 200
        try:
            pos = [
                float(query.get("x", [str(cur_pos[0])])[0]),
                float(query.get("y", [str(cur_pos[1])])[0]),
                float(query.get("z", [str(cur_pos[2])])[0]),
            ]
            fovy = float(query.get("fovy", [str(cur_fovy)])[0])
            self.actor.set_wrist_cam(pos, fovy)
            body = {"ok": True, "pos": pos, "fovy": fovy}
        except ValueError:
            status = 400
            body = {"ok": False, "reason": "参数格式错误"}
        encoded = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _get_arm_state(self) -> None:
        manager = LogicSystem.getInstance().get(ArmSimulateManager)
        body = json.dumps({"ok": True, "state": manager.get_state()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _reset(self) -> None:
        status = 200
        try:
            ARM_MANAGER = LogicSystem.getInstance().get(ArmSimulateManager)
            CUBE_MANAGER = LogicSystem.getInstance().get(CubeSimulateManager)
            ARM_MANAGER.reset()
            CUBE_MANAGER.reset()
            body = {"ok": True, "state": ARM_MANAGER.get_state()}
        except RuntimeError as e:
            status = 400
            body = {"ok": False, "reason": str(e)}
        encoded = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(encoded)))
        self.end_headers()
        self.wfile.write(encoded)

    def _set_joints(self) -> None:
        """接收 ?angles=度,度,...（6 个关节，可选第 7 个为夹爪开度 mm）。"""
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        raw = query.get("angles", [""])[0]
        ok = False
        reason = ""
        try:
            vals = [float(v) for v in raw.split(",")]
            if len(vals) in (6, 7):
                self.actor.set_angles(*vals[:6])
                if len(vals) == 7:
                    self.actor.set_gripper_mm(vals[6])
                ok = True
        except ValueError:
            reason = "参数格式错误"
        except RuntimeError as e:  # IK 解算中，手动控制被禁止
            reason = str(e)

        current = self.actor.get_state()
        body = json.dumps(
            {
                "ok": ok,
                "reason": reason,
                "angles": current["angles_deg"],
                "gripper_mm": current["gripper_mm"],
            }
        ).encode()
        self.send_response(200 if ok else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _move_to_pose(self) -> None:
        """/move?cube=1&gripper=10，或显式传入 pos/rpy/rot。

        rpy 为固定轴 Roll/Pitch/Yaw（度），旋转矩阵顺序为 Rz @ Ry @ Rx；
        cube=1 由 GraspSimulateManager 读取 Cube 当前实际位姿并匹配夹爪朝向。
        """
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        body = {"ok": False, "reason": ""}
        try:
            grip = query.get("gripper", [""])[0]
            gripper_mm = float(grip) if grip else None
            record = query.get("record", ["0"])[0] != "0"

            mgr = LogicSystem.getInstance().get(ArmSimulateManager)
            if mgr is None:
                body["reason"] = "ArmSimulateManager 未注册到 LogicSystem"
            elif query.get("cube", ["0"])[0] == "1":
                result = LogicSystem.getInstance().get(GraspSimulateManager).move_to_cube(
                    gripper_mm, record=record
                )
                body = {"ok": result.get("ok", False), "reason": result.get("reason", ""),
                        "ik": result}
            else:
                raw = query.get("pos", [""])[0]
                pos = [float(v) for v in raw.split(",")]
                if len(pos) != 3:
                    raise ValueError("pos 需要 x,y,z 三个数")

                rot = None
                if "rot" in query:
                    vals = [float(v) for v in query["rot"][0].split(",")]
                    if len(vals) != 9:
                        raise ValueError("rot 需要 9 个数（行主序 3x3）")
                    rot = np.array(vals).reshape(3, 3)
                elif "rpy" in query:
                    vals = [float(v) for v in query["rpy"][0].split(",")]
                    if len(vals) != 3:
                        raise ValueError("rpy 需要 Roll,Pitch,Yaw 三个角度")
                    rot = rpy_to_matrix(np.radians(vals))
                elif query.get("down", ["0"])[0] == "1":
                    rot = np.diag([1.0, -1.0, -1.0])

                result = mgr.move_to_pose(pos, rot, gripper_mm)
                body = {"ok": result.get("ok", False), "reason": result.get("reason", ""),
                        "pos": pos, "ik": result}
        except (ValueError, RuntimeError) as e:
            body["reason"] = str(e)

        data = json.dumps(body).encode()
        self.send_response(200 if body["ok"] else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, fmt: str, *args) -> None:
        pass  # 静默 HTTP 请求日志：拖滑块时 /set 洪水会拖慢调试控制台

    def _list_records(self) -> None:
        """记录列表；?dataset=xxx 时读该数据集目录里的记录（只读，不切换录制目录）。"""
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        dataset = query.get("dataset", [""])[0].strip()
        MONITOR = LogicSystem.getInstance().get(MonitorSimulateManager)
        try:
            records = MONITOR.list_records_from(dataset) if dataset else MONITOR.list_records()
        except KeyError:
            self._send_json({"ok": False, "reason": f"数据集 {dataset} 不存在"}, 404)
            return
        self._send_json({"ok": True, "records": records, "dataset": dataset or MONITOR.dataset_name})

    def _list_datasets(self) -> None:
        """数据盘下所有 LeRobot 数据集目录，供记录导入下拉框选择。"""
        MONITOR = LogicSystem.getInstance().get(MonitorSimulateManager)
        self._send_json({
            "ok": True,
            "datasets": MONITOR.list_datasets(),
            "current": MONITOR.dataset_name,
        })

    def _list_models(self) -> None:
        """ACT 模型枚举：key 是网页下拉框的选项值，available 表示 checkpoint 是否已就绪。"""
        MODELS = [
            {"key": KEY, "path": PATH, "available": Path(PATH).is_dir()}
            for KEY, PATH in config.POLICY_MODELS.items()
        ]
        self._send_json({"ok": True, "models": MODELS, "default": config.POLICY_DEFAULT_MODEL})

    def _record_path(self, record_id: str) -> None:
        """返回记录对应的数据集目录与 parquet 文件路径，供网页「定位」展示。"""
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        dataset = query.get("dataset", [""])[0].strip() or None
        try:
            info = LogicSystem.getInstance().get(MonitorSimulateManager).record_path(record_id, dataset=dataset)
        except (KeyError, ValueError) as e:
            reason = str(e.args[0]) if e.args else str(e)  # KeyError 的 str 会带引号，取原始消息
            self._send_json({"ok": False, "reason": reason}, 404)
            return
        self._send_json({"ok": True, **info})

    def _inspect_record(self, record_id: str) -> None:
        """逐帧返回画面与 state/action，供网页核对画面和动作是否同一时刻。"""
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        dataset = query.get("dataset", [""])[0].strip() or None
        try:
            info = LogicSystem.getInstance().get(MonitorSimulateManager).inspect_record(record_id, dataset=dataset)
        except (KeyError, ValueError) as e:
            reason = str(e.args[0]) if e.args else str(e)
            self._send_json({"ok": False, "reason": reason}, 404)
            return
        self._send_json({"ok": True, **info})

    def _export_record(self, record_id: str) -> None:
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        dataset = query.get("dataset", [""])[0].strip() or None
        monitor = LogicSystem.getInstance().get(MonitorSimulateManager)
        try:
            payload = monitor.export_record(record_id, dataset=dataset)
        except KeyError:
            body = json.dumps({"ok": False, "reason": f"记录 {record_id} 不存在"}).encode()
            self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        data = json.dumps(payload, ensure_ascii=False).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header(
            "Content-Disposition",
            f'attachment; filename="{record_id}.json"',
        )
        self.end_headers()
        self.wfile.write(data)

    def _import_record(self) -> None:
        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        try:
            data = json.loads(raw.decode("utf-8"))
            record_id = LogicSystem.getInstance().get(MonitorSimulateManager).import_record(data)
            body = json.dumps({"ok": True, "record_id": record_id}).encode()
            self.send_response(200)
        except Exception as e:
            body = json.dumps({"ok": False, "reason": str(e)}).encode()
            self.send_response(400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _replay_record(self, record_id: str) -> None:
        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        dataset = query.get("dataset", [""])[0].strip() or None
        result = LogicSystem.getInstance().get(MonitorSimulateManager).replay_record(record_id, dataset=dataset)
        body = json.dumps({"ok": result.get("ok", False), **result}).encode()
        self.send_response(200 if result.get("ok") else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
