"""BrainActor：LLM 的薄包装。

只负责"组请求 → 调 API → 返回原始文本"，不知道状态机、不知道技能、不知道仿真。
接入参数统一由 brainConfig 提供。
"""

from __future__ import annotations

import base64
from typing import Any, Optional

import requests

from brain_controller.brain.brainConfig import BRAIN_API_BASE, BRAIN_API_KEY, BRAIN_MODEL


class BrainActor:
    """OpenAI chat-completions 格式的最小客户端。"""

    TIMEOUT_S: float = 90.0
    MAX_TOKENS: int = 512
    TEMPERATURE: float = 0.0

    # ---------- 生命周期 ----------
    def __init__(self) -> None:
        self._base_url: str = ""
        self._api_key: str = ""
        self._model: str = ""
        self._session: requests.Session = requests.Session()
        self._vision: bool = True  # 后端是否支持图像输入，被拒绝一次后永久降级
        self._use_images: bool = True  # 前端可关：关闭后不往请求里塞图片

    def init(self) -> None:
        """从 brainConfig 读配置。缺任意一项即视为未配置，之后 request() 直接拒绝。"""
        self._base_url = BRAIN_API_BASE.rstrip("/")
        self._api_key = BRAIN_API_KEY
        self._model = BRAIN_MODEL
        if not (self._base_url and self._api_key and self._model):
            print("[BrainActor] brainConfig 缺少 API 配置，LLM 不可用")

    def unload(self) -> None:
        self._session.close()

    # ---------- Set ----------
    def set_use_images(self, enabled: bool) -> None:
        """总开关：关闭后所有请求都只发文本，用于省 token 的流程测试。"""
        self._use_images = enabled

    # ---------- Get ----------
    @property
    def ready(self) -> bool:
        """三项配置齐全才算可用。"""
        return bool(self._base_url and self._api_key and self._model)

    @property
    def model(self) -> str:
        return self._model

    @property
    def use_images(self) -> bool:
        return self._use_images

    # ---------- 其他 ----------
    def request(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[list[bytes]] = None,
    ) -> Optional[str]:
        """一次对话请求，返回助手回复的文本；images 为 JPEG 字节，None 表示纯文本。

        任何失败（网络、超时、非 200、回复结构不对）返回 None，
        由 BrainController 决定怎么处理——这里不抛异常。
        若后端明确拒绝图像（400 且提到 image / vision），自动去掉图片重试一次，
        并记住该后端不支持视觉，后续请求不再传图。
        """
        if not self.ready:
            return None

        USE_IMAGES = bool(images) and self._vision and self._use_images
        TEXT, ERROR = self._request_once(system_prompt, user_prompt, images if USE_IMAGES else None)
        if TEXT is not None:
            return TEXT
        if USE_IMAGES and self._is_vision_rejected(ERROR):
            self._vision = False
            print("[BrainActor] 后端拒绝图像输入，后续请求降级为纯文本")
            TEXT, _ = self._request_once(system_prompt, user_prompt, None)
        return TEXT

    def _request_once(
        self,
        system_prompt: str,
        user_prompt: str,
        images: Optional[list[bytes]],
    ) -> tuple[Optional[str], Optional[str]]:
        """发一次请求，返回 (回复文本, 错误描述)；两者必有其一为 None。"""
        PAYLOAD: dict[str, Any] = {
            "model": self._model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": self._build_content(user_prompt, images)},
            ],
            "temperature": self.TEMPERATURE,
            "max_tokens": self.MAX_TOKENS,
        }
        HEADERS: dict[str, str] = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }

        try:
            RESPONSE = self._session.post(
                f"{self._base_url}/chat/completions",
                json=PAYLOAD,
                headers=HEADERS,
                timeout=self.TIMEOUT_S,
            )
            if RESPONSE.status_code >= 400:
                return None, f"HTTP {RESPONSE.status_code}: {RESPONSE.text[:300]}"
            BODY = RESPONSE.json()
            return str(BODY["choices"][0]["message"]["content"]), None
        except (requests.RequestException, KeyError, IndexError, TypeError, ValueError) as EXC:
            print(f"[BrainActor] 请求失败: {EXC!r}")
            return None, repr(EXC)

    @staticmethod
    def _build_content(user_prompt: str, images: Optional[list[bytes]]) -> Any:
        """无图时就是字符串；有图时按 OpenAI chat 格式组 content 数组。"""
        if not images:
            return user_prompt
        CONTENT: list[dict[str, Any]] = [{"type": "text", "text": user_prompt}]
        for IMAGE in images:
            B64 = base64.b64encode(IMAGE).decode("ascii")
            CONTENT.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{B64}"},
            })
        return CONTENT

    @staticmethod
    def _is_vision_rejected(error: Optional[str]) -> bool:
        """后端明确表示不支持图像：HTTP 400 且错误体提到 image / vision。"""
        if not error or "400" not in error:
            return False
        LOWER = error.lower()
        return "image" in LOWER or "vision" in LOWER