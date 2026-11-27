"""控制端（Client）——运行在 4080 服务器上，通过键盘远程控制机械臂和底盘。

用法：
    python3 server_controller.py                        # 连 192.168.0.41:8888
    python3 server_controller.py --ip 192.168.0.41 --port 8888

按键：
  机械臂（每步 5°；上排加、下排减，与键盘位置一一对应）
    q / a    J1 底座
    w / s    J2 大臂
    e / d    J3 小臂
    r / f    J4 腕1
    t / g    J5 腕2
    y / h    J6 腕旋
    1        工作姿态（蓝灯 + 准备坐标）
    2        折叠休息（绿灯 + 卸力）

  夹爪
    o        张开
    c        夹紧

  底盘（长按移动，松手自动停车）
    ↑ / ↓    前进 / 后退
    ← / →    左转 / 右转

  其他
    空格     全部急停（机械臂 + 底盘）
    x        退出
"""

import argparse
import json
import os
import select
import socket
import sys
import termios
import tty

DEFAULT_IP = "192.168.0.41"
DEFAULT_PORT = 8888
JOINT_COUNT = 6
STEP = 5

# 底盘速度：线速度 m/s、角速度 rad/s（手册建议 max_vel_x 不超过 0.3）
BASE_LINEAR = 0.15
BASE_ANGULAR = 0.6

# 松手检测：超过这么久没收到方向键，就认为松手并自动停车（秒）
# 按住方向键时终端会持续重复发送按键，只要重复间隔小于该值就不会误停。
# 如果按住时出现走走停停，说明系统的按键重复延迟太长，可执行
#   xset r rate 250 30
# 把首次重复延迟调短，或把该值调大。
BASE_IDLE_TIMEOUT = 0.6

JOINT_NAMES = ["J1 底座", "J2 大臂", "J3 小臂", "J4 腕1", "J5 腕2", "J6 腕旋"]

# 关节键位 -> (关节下标, 方向)；上排 +1、下排 -1
KEY_MAP = {
    "q": (0, 1), "a": (0, -1),
    "w": (1, 1), "s": (1, -1),
    "e": (2, 1), "d": (2, -1),
    "r": (3, 1), "f": (3, -1),
    "t": (4, 1), "g": (4, -1),
    "y": (5, 1), "h": (5, -1),
}

# 方向键 -> (线速度, 角速度)；ROS 约定 angular.z 为正表示左转
BASE_KEYS = {
    "up": (BASE_LINEAR, 0.0),
    "down": (-BASE_LINEAR, 0.0),
    "left": (0.0, BASE_ANGULAR),
    "right": (0.0, -BASE_ANGULAR),
}

BASE_LABELS = {"up": "↑ 前进", "down": "↓ 后退", "left": "← 左转", "right": "→ 右转"}

"""
def setraw(fd, when=TCSAFLUSH):
    mode = tcgetattr(fd)
    mode[IFLAG] = mode[IFLAG] & ~(BRKINT | ICRNL | INPCK | ISTRIP | IXON)
    mode[OFLAG] = mode[OFLAG] & ~(OPOST)
    mode[CFLAG] = mode[CFLAG] & ~(CSIZE | PARENB)
    mode[CFLAG] = mode[CFLAG] | CS8
    mode[LFLAG] = mode[LFLAG] & ~(ECHO | ICANON | IEXTEN | ISIG)
    mode[CC][VMIN] = 1
    mode[CC][VTIME] = 0
    tcsetattr(fd, when, mode)
"""
ARROW_KEYS = {"A": "up", "B": "down", "C": "right", "D": "left"}


def read_key(fd: int) -> str:
    """在 raw 模式下读取一个按键。

    方向键在终端里是 ESC [ A/B/C/D 三字节序列，这里解析成
    up/down/left/right；单独按 Esc 返回 "esc"。

    必须用 os.read 逐字节读：sys.stdin 是带缓冲的 TextIOWrapper，
    它会把后续字节预读进自己的缓冲，导致 select 看不到数据、解析失败。
    """
    ch = os.read(fd, 1).decode("utf-8", "ignore")
    if ch != "\x1b":
        return ch
    seq = ""
    while len(seq) < 2:
        ready, _, _ = select.select([fd], [], [], 0.05)
        if not ready:
            break
        seq += os.read(fd, 1).decode("utf-8", "ignore")
    return ARROW_KEYS.get(seq[-1:], "esc")


def request(client: socket.socket, payload, timeout: float = 2.0) -> dict:
    """按行发送指令并同步等待执行端回执。payload 可以是 list 或 dict。"""
    client.settimeout(timeout)
    client.sendall((json.dumps(payload) + "\n").encode("utf-8"))
    data = client.recv(1024).decode("utf-8").strip()
    return json.loads(data) if data else {}


def sync_angles(client: socket.socket, fallback: list[float]) -> list[float]:
    """向执行端读取当前关节角；失败时返回 fallback。"""
    try:
        reply = request(client, {"cmd": "get_angles"}, timeout=5)
        if reply.get("ok") and isinstance(reply.get("angles"), list):
            return [float(v) for v in reply["angles"]]
    except (OSError, ValueError):
        pass
    return fallback


def main() -> None:
    parser = argparse.ArgumentParser(description="远程键盘控制机械臂和底盘（TCP Client）")
    parser.add_argument("--ip", default=DEFAULT_IP, help="机器人 IP")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="机器人端口")
    args = parser.parse_args()

    try:
        client = socket.create_connection((args.ip, args.port), timeout=5)
    except OSError as exc:
        print(f"连接失败 {args.ip}:{args.port} -> {exc}")
        print("请确认：机器人端 robot_server.py 已启动、IP 正确、端口未被防火墙拦截")
        return

    client.settimeout(2.0)
    print(f"已连接机器人执行端 {args.ip}:{args.port}")

    # 先同步真实姿态，避免从全 0 起步导致机械臂猛跳
    angles = [0.0] * JOINT_COUNT
    work_enabled = False
    try:
        reply = request(client, {"cmd": "get_angles"})
        if reply.get("ok") and isinstance(reply.get("angles"), list):
            angles = [float(v) for v in reply["angles"]]
            work_enabled = bool(reply.get("work_enabled", False))
            print(f"已同步当前关节角: {angles}")
        else:
            print(f"读取关节角失败，从全 0 开始: {reply}")
    except (OSError, ValueError) as exc:
        print(f"读取关节角失败，从全 0 开始: {exc}")

    print("=== 远程键盘控制（机械臂每步 %d°）===" % STEP)
    print("机械臂: q/a J1 | w/s J2 | e/d J3 | r/f J4 | t/g J5 | y/h J6")
    print("姿态:   1 工作/初始姿态(蓝灯) | 2 先回初始再折叠(绿灯+卸力)")
    print("夹爪:   o 张开 | c 夹紧")
    print("底盘:   长按 ↑ 前进 | ↓ 后退 | ← 左转 | → 右转（松手自动停）")
    print("其他:   p 读取6个关节角 | 空格 全部急停 | x 退出")

    # 整个主循环期间保持 raw 模式，避免每次按键重置终端时丢掉快速连按的输入
    stdin_fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(stdin_fd)
    tty.setraw(stdin_fd)

    base_vx, base_wz = 0.0, 0.0  # 底盘当前目标速度

    def stop_base() -> None:
        """停车并把本地底盘状态清零。"""
        nonlocal base_vx, base_wz
        if not base_vx and not base_wz:
            return
        try:
            request(client, {"cmd": "base_stop"})
        except (OSError, ValueError) as exc:
            print(f"底盘停车下发失败: {exc}")
        base_vx = base_wz = 0.0

    try:
        while True:
            # 超时没收到方向键 = 已松手，立即停车
            ready, _, _ = select.select([stdin_fd], [], [], BASE_IDLE_TIMEOUT)
            if not ready:
                if base_vx or base_wz:
                    stop_base()
                    print("底盘: 松手停车")
                continue

            key = read_key(stdin_fd)

            if not key or key == "x" or key == "\x03":  # EOF / x / Ctrl+C
                break

            if key == " ":
                # 全部急停：底盘先停，避免车还在冲
                stop_base()
                try:
                    request(client, {"cmd": "stop"})
                except (OSError, ValueError) as exc:
                    print(f"急停下发失败: {exc}")
                print("已急停（机械臂 + 底盘）")
                continue

            if key in BASE_KEYS:
                vx, wz = BASE_KEYS[key]
                # 方向不变就不重复下发，按住时只有终端重复按键在刷新"未松手"
                if (vx, wz) != (base_vx, base_wz):
                    try:
                        reply = request(client, {"cmd": "base", "vx": vx, "wz": wz}, timeout=5)
                    except (OSError, ValueError) as exc:
                        print(f"底盘指令下发失败: {exc}")
                        continue
                    if reply.get("ok"):
                        base_vx, base_wz = vx, wz
                        print(f"底盘: {BASE_LABELS[key]}（松手停车）")
                    else:
                        print(f"底盘不可用: {reply.get('error', reply)}")
                continue

            # 按了其他任何键，先确保底盘停稳，避免边调机械臂边乱跑
            stop_base()

            if key == "p":
                try:
                    reply = request(client, {"cmd": "get_angles"}, timeout=5)
                except (OSError, ValueError) as exc:
                    print(f"读取关节角失败: {exc}")
                    continue
                values = reply.get("angles")
                if reply.get("ok") and isinstance(values, list) and len(values) == JOINT_COUNT:
                    angles = [float(value) for value in values]
                    gripper_value = reply.get("gripper_value")
                    angle_text = ", ".join(f"{value:.2f}°" for value in angles)
                    gripper_text = "未知" if gripper_value is None else f"{gripper_value}°"
                    print(f"【{angle_text}】夹爪角度：{gripper_text}")
                else:
                    print(f"读取关节角失败: {reply.get('error', reply)}")
                continue

            if key == "1":
                print("正在移动到工作姿态...")
                try:
                    reply = request(client, {"cmd": "work_pose"}, timeout=30)
                except (OSError, ValueError) as exc:
                    print(f"工作姿态下发失败: {exc}")
                    continue
                if reply.get("ok"):
                    angles = sync_angles(client, angles)
                    work_enabled = True
                    print(f"已到工作姿态（蓝灯），当前角度: {angles}")
                else:
                    print(f"执行端返回错误: {reply.get('error', reply)}")
                continue

            if key == "2":
                print("正在折叠复位并卸力，请稍等...")
                try:
                    reply = request(client, {"cmd": "rest_pose"}, timeout=70)
                except (OSError, ValueError) as exc:
                    print(f"休息姿态下发失败: {exc}")
                    continue
                if reply.get("ok"):
                    # 进入 2 状态后，机械臂关节和夹爪控制全部锁定。
                    angles = sync_angles(client, angles)
                    work_enabled = False
                    print(f"已回到初始位置并卸力（机械臂控制已锁定），当前角度: {angles}")
                else:
                    print(f"执行端返回错误: {reply.get('error', reply)}")
                continue

            if key == "o" or key == "c":
                if not work_enabled:
                    print("机械臂已锁定，请先按 1 进入工作状态")
                    continue
                opening = key == "o"
                try:
                    reply = request(
                        client,
                        {"cmd": "gripper_open" if opening else "gripper_close"},
                        timeout=5,
                    )
                except (OSError, ValueError) as exc:
                    print(f"夹爪指令下发失败: {exc}")
                    continue
                if reply.get("ok"):
                    print("夹爪: 张开" if opening else "夹爪: 夹紧")
                else:
                    print(f"执行端返回错误: {reply.get('error', reply)}")
                continue

            if key not in KEY_MAP:
                continue
            if not work_enabled:
                print("机械臂已锁定，请先按 1 进入工作状态")
                continue

            idx, sign = KEY_MAP[key]
            target = list(angles)
            target[idx] += sign * STEP

            try:
                reply = request(client, target)
            except (OSError, ValueError) as exc:
                print(f"下发失败: {exc}")
                break

            if reply.get("ok", False):
                # 以执行端回执为准，保证本地状态与真机一致
                if isinstance(reply.get("angles"), list):
                    angles = [float(v) for v in reply["angles"]]
                else:
                    angles = target
                print(f"{JOINT_NAMES[idx]}: {angles[idx]:.1f}°")
            else:
                print(f"执行端返回错误: {reply.get('error', reply)}")
    finally:
        termios.tcsetattr(stdin_fd, termios.TCSADRAIN, old_settings)
        try:
            request(client, {"cmd": "base_stop"})
        except (OSError, ValueError):
            pass
        client.close()
        print("已断开连接")


if __name__ == "__main__":
    main()
