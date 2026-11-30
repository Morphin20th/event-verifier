import logging
from typing import Literal

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.settings.settings import settings

logger = logging.getLogger(__name__)

E5Prefix = Literal["passage", "query"]


class TextEmbedder:
    """Lazy-loaded E5 text encoder supporting batch and single-text inference."""

    def __init__(
        self,
        model_name: str = settings.embedding_model_name,
        batch_size: int = settings.embedding_batch_size,
        use_fp16: bool = True,
    ) -> None:
        self.model_name = model_name
        self.batch_size = batch_size
        self.use_fp16 = use_fp16
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._model: SentenceTransformer | None = None

    @property
    def model(self) -> SentenceTransformer:
        if self._model is None:
            token = (
                settings.hf_token.get_secret_value()
                if settings.hf_token
                else None
            )
            model_kwargs = (
                {"torch_dtype": torch.float16}
                if (self.device == "cuda" and self.use_fp16)
                else {}
            )
            logger.info(
                "Loading embedding model %s on %s...",
                self.model_name,
                self.device,
            )
            self._model = SentenceTransformer(
                self.model_name,
                device=self.device,
                token=token,
                model_kwargs=model_kwargs,
            )
        return self._model

    def encode_texts(
        self,
        texts: list[str],
        prefix: E5Prefix = "passage",
        show_progress_bar: bool = True,
    ) -> np.ndarray:
        """Encode a batch of texts into L2-normalized float32 embeddings."""
        if not texts:
            return np.empty((0, settings.embedding_dim), dtype=np.float32)

        prefixed = [f"{prefix}: {t}" for t in texts]
        embeddings = self.model.encode(
            prefixed,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=show_progress_bar,
        )
        return embeddings.astype(np.float32)

    def encode_one(
        self, text: str, prefix: E5Prefix = "passage"
    ) -> np.ndarray:
        """Encode a single text string into an L2-normalized float32 vector."""
        return self.encode_texts(
            [text], prefix=prefix, show_progress_bar=False
        )[0]
