"""
Embedding Provider 抽象层。

定义了文本向量化的统一接口，供 GraphEngine 在存储和检索时调用。
具体的 Embedding 模型实现由子类提供。

设计目标：
    - 与具体的 Embedding 模型（OpenAI / Sentence-Transformers / 本地模型）解耦
    - 提供同步的批量编码接口，减少 API 调用次数
    - 占位实现允许在未配置 Embedding 时优雅降级

接入新的 Embedding 模型：
    1. 继承 BaseEmbeddingProvider
    2. 实现 embed_texts() 方法
    3. 在 get_embedding_provider() 工厂函数中注册
    4. 在 .env 中设置 EMBEDDING_PROVIDER 和对应参数

示例（接入 OpenAI）::

    class OpenAIEmbeddingProvider(BaseEmbeddingProvider):
        def __init__(self):
            super().__init__(dimension=1536)  # text-embedding-3-small
            from openai import OpenAI
            self.client = OpenAI()

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            resp = self.client.embeddings.create(
                model="text-embedding-3-small",
                input=texts,
            )
            return [item.embedding for item in resp.data]

示例（接入 Sentence-Transformers）::

    class STEmbeddingProvider(BaseEmbeddingProvider):
        def __init__(self, model_name: str = "BAAI/bge-m3"):
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(model_name)
            super().__init__(dimension=self.model.get_sentence_embedding_dimension())

        def embed_texts(self, texts: list[str]) -> list[list[float]]:
            return self.model.encode(texts, normalize_embeddings=True).tolist()
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

from vngen.config.settings import get_settings

logger = logging.getLogger(__name__)


class BaseEmbeddingProvider(ABC):
    """
    Embedding Provider 抽象基类。

    所有具体的 Embedding 实现都必须继承此类并实现 embed_texts()。

    Attributes:
        dimension: 向量维度。用于创建 Neo4j 向量索引时声明维度。
    """

    def __init__(self, dimension: int) -> None:
        self.dimension = dimension

    @abstractmethod
    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """
        将文本列表批量编码为向量。

        Args:
            texts: 要编码的文本列表。

        Returns:
            与 texts 等长的向量列表，每个向量为 float 列表。
        """
        raise NotImplementedError

    def embed_text(self, text: str) -> list[float]:
        """
        单条文本编码的便捷方法。

        默认实现调用 embed_texts 并取第一个结果。
        子类可根据需要覆盖以提供更高效的单条编码。

        Args:
            text: 要编码的单条文本。

        Returns:
            float 列表形式的向量。
        """
        return self.embed_texts([text])[0]


class PlaceholderEmbeddingProvider(BaseEmbeddingProvider):
    """
    占位 Embedding Provider。

    在用户尚未配置真实 Embedding 模型时使用。
    所有方法都会抛出 NotImplementedError 并给出清晰的引导信息。

    这个类的存在是为了让系统在没有 Embedding 的情况下
    仍然能正常启动和运行（Phase 1/2 功能不受影响），
    只有在实际触发向量检索时才会报错。
    """

    def __init__(self) -> None:
        # 维度设为 0 表示未配置
        super().__init__(dimension=0)
        logger.warning(
            "使用 PlaceholderEmbeddingProvider — 向量检索功能不可用。"
            "请在 .env 中设置 EMBEDDING_PROVIDER 以启用。"
        )

    def embed_texts(self, texts: list[str]) -> list[list[float]]:
        """占位实现：抛出引导性错误。"""
        raise NotImplementedError(
            "当前使用的是占位 Embedding Provider，无法进行向量编码。\n"
            "请按以下步骤接入真实的 Embedding 模型：\n"
            "  1. 在 vngen/llm/embeddings.py 中实现 BaseEmbeddingProvider 子类\n"
            "  2. 在 get_embedding_provider() 工厂函数中注册\n"
            "  3. 在 .env 中设置 EMBEDDING_PROVIDER=<your_provider>\n"
            "  4. 设置 EMBEDDING_DIMENSION=<向量维度>\n"
            "参考文件顶部的示例代码。"
        )


# ---------------------------------------------------------------------------
# 工厂函数
# ---------------------------------------------------------------------------

# 缓存单例，避免重复初始化（特别是本地模型加载耗时的场景）
_embedding_provider_instance: BaseEmbeddingProvider | None = None


def get_embedding_provider() -> BaseEmbeddingProvider:
    """
    获取 Embedding Provider 单例。

    根据 Settings.embedding_provider 配置选择具体实现。
    首次调用时初始化，后续复用同一实例。

    Returns:
        BaseEmbeddingProvider 实例。

    目前支持的 provider 值：
        - "placeholder"（默认）：占位实现，不支持实际编码
        - 未来接入时在下方 if/elif 分支中添加即可

    # ---------------------------------------------------------------
    # TODO: 接入真实 Embedding 模型时，在此处添加分支。
    #
    # 示例：
    #   elif provider_name == "openai":
    #       from vngen.llm.providers.openai_embedding import OpenAIEmbeddingProvider
    #       _embedding_provider_instance = OpenAIEmbeddingProvider()
    #
    #   elif provider_name == "sentence_transformers":
    #       from vngen.llm.providers.st_embedding import STEmbeddingProvider
    #       _embedding_provider_instance = STEmbeddingProvider(
    #           model_name=settings.embedding_model_name,
    #       )
    # ---------------------------------------------------------------
    """
    global _embedding_provider_instance

    if _embedding_provider_instance is not None:
        return _embedding_provider_instance

    settings = get_settings()
    provider_name = settings.embedding_provider

    if provider_name == "placeholder":
        _embedding_provider_instance = PlaceholderEmbeddingProvider()
    else:
        raise ValueError(
            f"未知的 EMBEDDING_PROVIDER: '{provider_name}'。"
            f"当前仅支持: 'placeholder'。"
            f"请参考 vngen/llm/embeddings.py 中的示例代码接入新的 provider。"
        )

    return _embedding_provider_instance


def reset_embedding_provider() -> None:
    """
    重置 Embedding Provider 单例。

    仅在测试或动态切换 provider 时使用。
    """
    global _embedding_provider_instance
    _embedding_provider_instance = None
