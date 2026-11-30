import logging

import pandas as pd

from src.nlp.embedder import TextEmbedder
from src.settings.settings import settings
from src.storage.db import init_schema
from src.storage.repositories import MessageRepository
from src.settings.logging_config import setup_logging

logger = logging.getLogger(__name__)


def load_prepared_messages() -> pd.DataFrame:
    """Filter short noise and attach per-message comment aggregates."""
    messages = pd.read_parquet(settings.messages_parquet_path)
    before = len(messages)

    messages = messages[
        messages["text"].str.strip().str.len() >= settings.min_text_length
    ].copy()
    logger.info(
        "Filtered messages by min_text_length=%d: %d -> %d",
        settings.min_text_length,
        before,
        len(messages),
    )

    comments = pd.read_parquet(
        settings.comments_parquet_path,
        columns=["message_id", "user_name", "text"],
    )
    comments["text_len"] = comments["text"].str.len()

    stats = comments.groupby("message_id", as_index=False).agg(
        unique_commenters=("user_name", "nunique"),
        avg_comment_len=("text_len", "mean"),
    )

    merged = messages.merge(stats, on="message_id", how="left")
    merged["unique_commenters"] = (
        merged["unique_commenters"].fillna(0).astype(int)
    )
    merged["avg_comment_len"] = (
        merged["avg_comment_len"].fillna(0.0).astype(float)
    )
    return merged


def main() -> None:
    setup_logging()
    init_schema()
    df = load_prepared_messages()

    embedder = TextEmbedder()
    embeddings = embedder.encode_texts(df["text"].tolist(), prefix="passage")

    MessageRepository().bulk_insert(df, embeddings)


if __name__ == "__main__":
    main()
