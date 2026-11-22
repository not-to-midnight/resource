import json
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler
from pathlib import Path

from function.LogicSystem import LogicSystem

from . import config
from .arm_actor import ArmActor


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
        elif path.startswith("/records/") and path.endswith("/export"):
            record_id = path[len("/records/"):-len("/export")]
            self._export_record(record_id)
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

    def _randomize_cube(self) -> None:

        from .arm_manager import ArmSimulateManager

        state = LogicSystem.getInstance().get(ArmSimulateManager).randomize_cube()
        body = json.dumps({"ok": True, **state}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _get_cube_state(self) -> None:
        from .arm_manager import ArmSimulateManager

        state = LogicSystem.getInstance().get(ArmSimulateManager).get_cube_state()
        body = json.dumps({"ok": True, **state}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _loop_start(self) -> None:
        from .arm_manager import ArmSimulateManager

        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        try:
            count = int(query.get("count", ["10"])[0])
        except ValueError:
            count = 10
        record = query.get("record", ["0"])[0] != "0"
        result = LogicSystem.getInstance().get(ArmSimulateManager).start_loop(count, record)
        body = json.dumps(result).encode()
        self.send_response(200 if result.get("ok") else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _loop_stop(self) -> None:
        from .arm_manager import ArmSimulateManager

        body = json.dumps(LogicSystem.getInstance().get(ArmSimulateManager).stop_loop()).encode()
        self.send_response(200)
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
        from function.LogicSystem import LogicSys
        from .arm_manager import ArmSimulateManager

        manager = LogicSys.get(ArmSimulateManager)
        body = json.dumps({"ok": True, "state": manager.get_state()}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _reset(self) -> None:
        from function.LogicSystem import LogicSys
        from .arm_manager import ArmSimulateManager

        status = 200
        try:
            manager = LogicSys.get(ArmSimulateManager)
            manager.reset()
            body = {"ok": True, "state": manager.get_state()}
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
        cube=1 由 ArmManager 读取 Cube 当前实际位姿并匹配夹爪朝向。
        """
        import numpy as np
        from simulate.motion.ik import rpy_to_matrix

        query = urllib.parse.parse_qs(urllib.parse.urlparse(self.path).query)
        body = {"ok": False, "reason": ""}
        try:
            grip = query.get("gripper", [""])[0]
            gripper_mm = float(grip) if grip else None
            record = query.get("record", ["0"])[0] != "0"

            # 通过 LogicSys 服务定位拿 manager（局部 import 避免循环依赖）
            from function.LogicSystem import LogicSys
            from .arm_manager import ArmSimulateManager

            mgr = LogicSys.get(ArmSimulateManager)
            if mgr is None:
                body["reason"] = "ArmSimulateManager 未注册到 LogicSys"
            elif query.get("cube", ["0"])[0] == "1":
                result = mgr.move_to_cube(gripper_mm, record=record)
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

                result = mgr.move_to_pose(pos, rot, gripper_mm, record=record)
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
        from function.LogicSystem import LogicSys
        from simulate.monitor_simulate.monitor_simulate_manager import MonitorSimulateManager

        body = json.dumps(
            {"ok": True, "records": LogicSys.get(MonitorSimulateManager).list_records()}
        ).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _export_record(self, record_id: str) -> None:
        from function.LogicSystem import LogicSys
        from simulate.monitor_simulate.monitor_simulate_manager import MonitorSimulateManager

        monitor = LogicSys.get(MonitorSimulateManager)
        try:
            payload = monitor.export_record(record_id)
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
        from function.LogicSystem import LogicSys
        from simulate.monitor_simulate.monitor_simulate_manager import MonitorSimulateManager

        length = int(self.headers.get("Content-Length", "0") or "0")
        raw = self.rfile.read(length) if length > 0 else b""
        try:
            data = json.loads(raw.decode("utf-8"))
            record_id = LogicSys.get(MonitorSimulateManager).import_record(data)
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
        from function.LogicSystem import LogicSys
        from .arm_manager import ArmSimulateManager

        result = LogicSys.get(ArmSimulateManager).replay_record(record_id)
        body = json.dumps({"ok": result.get("ok", False), **result}).encode()
        self.send_response(200 if result.get("ok") else 400)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)
