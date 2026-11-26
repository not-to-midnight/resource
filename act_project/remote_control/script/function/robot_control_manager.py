"""机器人网页控制程序的 LogicSys Manager 适配器。"""

import os
import sys
from typing import Optional

from function.LogicSystem import BaseService

_SCRIPT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_REMOTE_CONTROL_DIR = os.path.dirname(_SCRIPT_DIR)
if _REMOTE_CONTROL_DIR not in sys.path:
    sys.path.insert(0, _REMOTE_CONTROL_DIR)

from web_controller import WebControllerApplication


class RobotControlManager(BaseService):
    """管理机器人 TCP 控制、网页控制和 SSH 终端服务。"""

    # Lifecycle
    def __init__(self) -> None:
        self._application: Optional[WebControllerApplication] = None

    def init(self) -> None:
        from function.startboot_config import (
            ALLOW_REMOTE_TERMINAL,
            ROBOT_IP,
            ROBOT_PORT,
            SSH_USER,
            WEB_HOST,
            WEB_PORT,
        )

        self._application = WebControllerApplication(
            robot_ip=ROBOT_IP,
            robot_port=ROBOT_PORT,
            host=WEB_HOST,
            port=WEB_PORT,
            ssh_user=SSH_USER,
            allow_remote_terminal=ALLOW_REMOTE_TERMINAL,
        )
        self._application.start(background=True)

    def unload(self) -> None:
        if self._application is not None:
            self._application.stop()
            self._application = None
