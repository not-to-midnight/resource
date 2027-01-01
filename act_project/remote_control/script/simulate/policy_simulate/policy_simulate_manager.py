"""PolicySimulateManager：ACT 策略推理业务入口。

职责：按需加载训练好的 ACT checkpoint，把一帧观测（7 维 state + 腕部 RGB 图）
转换成 7 维动作。图像采集与运动执行分别属于 Env/Arm 侧，本类只做策略推理。
"""

import threading
from typing import Any, Optional

import numpy as np

from function.LogicSystem import BaseService

from simulate.config import POLICY_CHECKPOINT, POLICY_ROBOT_TYPE, POLICY_TASK


class PolicySimulateManager(BaseService):
    """ACT 策略的加载与单步推理（由 LogicSystem 驱动生命周期）。"""

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._policy: Any = None
        self._preprocessor: Any = None
        self._postprocessor: Any = None
        self._device: Any = None
        self._checkpoint: Optional[str] = None
        self._load_lock: threading.Lock = threading.Lock()

    def init(self, *args: Any, **kwargs: Any) -> None:
        """不预加载：没人调用推理时不占显存。"""
        return

    def unload(self) -> None:
        self.stop()

    def start(self) -> None:
        return

    def stop(self) -> None:
        self._policy = None
        self._preprocessor = None
        self._postprocessor = None
        self._device = None
        self._checkpoint = None
        import sys

        if "torch" in sys.modules:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # ---------- Set ----------
    def set_checkpoint(self, checkpoint: str) -> None:
        """切换 checkpoint；已加载的旧策略会被丢弃，下次推理重新加载。"""
        if checkpoint == self._checkpoint:
            return
        self._policy = None
        self._preprocessor = None
        self._postprocessor = None
        self._device = None
        self._checkpoint = checkpoint

    # ---------- Get ----------
    @property
    def ready(self) -> bool:
        return self._policy is not None

    @property
    def checkpoint(self) -> str:
        return self._checkpoint or POLICY_CHECKPOINT

    @property
    def device(self) -> str:
        return "未加载" if self._device is None else str(self._device)

    # ---------- 其他 ----------
    def reset(self) -> None:
        """清空策略内部动作队列；不调用会沿用上一回合没执行完的动作。"""
        if self._policy is not None:
            self._policy.reset()

    def predict(self, state: Any, image: Any) -> list[float]:
        """输入 7 维 state 与 HWC uint8 图像，返回 7 维动作。"""
        POLICY, PREPROCESSOR, POSTPROCESSOR, DEVICE = self._load()
        from lerobot.utils.control_utils import predict_action

        OBSERVATION = {
            "observation.state": np.asarray(state, dtype=np.float32),
            "observation.images.wrist": np.asarray(image, dtype=np.uint8),
        }
        ACTION = predict_action(
            OBSERVATION,
            POLICY,
            DEVICE,
            PREPROCESSOR,
            POSTPROCESSOR,
            use_amp=False,
            task=POLICY_TASK,
            robot_type=POLICY_ROBOT_TYPE,
        )
        return [float(value) for value in ACTION.reshape(-1)]

    def _load(self) -> tuple[Any, Any, Any, Any]:
        """线程安全地懒加载策略、预处理与后处理。"""
        with self._load_lock:
            if self._policy is not None:
                return self._policy, self._preprocessor, self._postprocessor, self._device

            import os

            import torch
            from lerobot.configs.policies import PreTrainedConfig
            from lerobot.policies.act.modeling_act import ACTPolicy
            from lerobot.policies.factory import make_pre_post_processors

            PATH = self.checkpoint
            if not os.path.isdir(PATH):
                raise FileNotFoundError(f"找不到 checkpoint 目录：{PATH}")

            # 训练配置里写的是 cuda；本机没有可用 GPU 时退回 cpu，预处理也要跟着改
            DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            CONFIG = PreTrainedConfig.from_pretrained(PATH)
            POLICY = ACTPolicy.from_pretrained(PATH)
            POLICY.to(DEVICE)
            POLICY.eval()
            PREPROCESSOR, POSTPROCESSOR = make_pre_post_processors(
                policy_cfg=CONFIG,
                pretrained_path=PATH,
                preprocessor_overrides={"device_processor": {"device": str(DEVICE)}},
            )
            self._policy = POLICY
            self._preprocessor = PREPROCESSOR
            self._postprocessor = POSTPROCESSOR
            self._device = DEVICE
            print(f"[PolicySimulate] 已加载 {PATH}（{DEVICE}）")
            return POLICY, PREPROCESSOR, POSTPROCESSOR, DEVICE
