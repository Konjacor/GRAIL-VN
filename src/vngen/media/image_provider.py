"""
图片生成 Provider（可插拔接口）。

职责：
    提供统一的图片生成接口，后端可切换为 mock / stable_diffusion / dall_e / comfyui。

    当前实现：
        - MockImageProvider: 返回占位 URL，不调用任何真实 API
          格式：mock://anchor/{safe_name}.png

    接入真实 API 时，继承 BaseImageProvider 并实现 generate() 方法，
    然后在 get_image_provider() 中按 provider 名称分发即可。

使用方式::

    from vngen.media.image_provider import get_image_provider
    from vngen.config.settings import get_settings

    provider = get_image_provider(get_settings())
    url = provider.generate(prompt="silver hair, blue eyes, anime style", name="Alice")
"""

from __future__ import annotations

import logging
import re
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BaseImageProvider(ABC):
    """图片生成 Provider 基类。"""

    @abstractmethod
    def generate(self, prompt: str, name: str = "") -> str:
        """
        根据 prompt 生成图片，返回可访问的 URL（或占位字符串）。

        Args:
            prompt: 图片生成提示词（英文，SD/ComfyUI 格式）。
            name: 角色名或标识符，用于命名文件/占位 URL。

        Returns:
            图片 URL 字符串。mock 模式返回占位 URL，真实模式返回实际地址。
        """


class MockImageProvider(BaseImageProvider):
    """
    Mock 图片生成 Provider。

    不调用任何真实 API，直接返回占位 URL。
    格式：mock://anchor/{safe_name}.png

    用途：
        - 开发/测试阶段保持管线可运行
        - 锚点 URL 占位，待真实 API 接入后替换
    """

    def generate(self, prompt: str, name: str = "") -> str:
        safe = re.sub(r"[^\w\-]", "_", name) if name else "character"
        url = f"mock://anchor/{safe}.png"
        logger.debug("MockImageProvider: 生成占位 URL=%s (prompt 已忽略)", url)
        return url


def get_image_provider(settings: object) -> BaseImageProvider:
    """
    根据 settings.image_api_provider 返回对应的图片生成 Provider 实例。

    目前仅实现 mock；接入真实 API 时在此处添加分支。

    Args:
        settings: Settings 实例，读取 image_api_provider / image_api_key / image_api_endpoint。

    Returns:
        BaseImageProvider 实例。
    """
    provider_name = getattr(settings, "image_api_provider", "mock").lower()

    if provider_name == "mock":
        return MockImageProvider()

    # --- 真实 provider 接入点 ---
    # if provider_name == "stable_diffusion":
    #     return StableDiffusionProvider(
    #         endpoint=settings.image_api_endpoint,
    #         api_key=settings.image_api_key,
    #     )
    # if provider_name == "dall_e":
    #     return DallEProvider(api_key=settings.image_api_key)

    logger.warning(
        "未知 IMAGE_API_PROVIDER='%s'，回退到 mock 模式", provider_name
    )
    return MockImageProvider()
