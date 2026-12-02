import os
import sys

# 只把 script/ 放入 sys.path：LogicSystem 统一以 function.LogicSystem 导入，
# 避免同一文件被当成两个模块（LogicSystem / function.LogicSystem）而产生两个单例。
_SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from function.LogicSystem import LogicSystem
from function.TaskSystem import TaskSystem


class StartBoot:
    def __init__(self) -> None:
        self.task_system: TaskSystem = TaskSystem.getInstance()
        self.logic_system: LogicSystem = LogicSystem.getInstance()

    def start(self) -> None:
        print("[StartBoot] 初始化系统...")
        self.task_system.init()
        self.logic_system.init()  # 读 default_services 配置，批量 register + init
        print("[StartBoot] 当前状态:", self.logic_system.status())

    def stop(self) -> None:
        self.logic_system.unload()
        self.task_system.unload()
        print("[StartBoot] 已卸载")

    # --- 预留钩子：服务器返回数据时再调 ---
    def load_post(self, *args, **kwargs):
        self.logic_system.load_post(*args, **kwargs)


if __name__ == "__main__":
    boot = StartBoot()
    try:
        boot.start()
        # 等待 Ctrl+C
        import signal
        signal.pause()
    except KeyboardInterrupt:
        boot.stop()
