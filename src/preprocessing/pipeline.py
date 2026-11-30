import logging
from pathlib import Path

import pandas as pd

from src.preprocessing.normalizer import normalize_message
from src.preprocessing.reader import read_messages

logger = logging.getLogger(__name__)

MESSAGE_COLUMNS = [
    "message_id",
    "channel",
    "text",
    "published_at",
    "comments_count",
]

COMMENT_COLUMNS = [
    "message_id",
    "comment_index",
    "user_name",
    "text",
    "published_at",
]


def run_pipeline(
    data_dir: Path,
    messages_output_path: Path,
    comments_output_path: Path,
) -> None:
    """Run preprocessing pipeline and save messages and comments."""
    messages = []
    comments = []

    for message_id, message in read_messages(data_dir):
        normalized_message, normalized_comments = normalize_message(
            message=message,
            message_id=message_id,
        )

        messages.append(normalized_message)
        comments.extend(normalized_comments)

    if not messages:
        logger.warning("No valid messages found")
        return

    messages_df = pd.DataFrame(messages, columns=MESSAGE_COLUMNS)
    comments_df = pd.DataFrame(comments, columns=COMMENT_COLUMNS)

    messages_output_path.parent.mkdir(parents=True, exist_ok=True)
    comments_output_path.parent.mkdir(parents=True, exist_ok=True)

    messages_df.to_parquet(messages_output_path, index=False)
    comments_df.to_parquet(comments_output_path, index=False)

    logger.info(
        "Processed %d messages -> %s", len(messages_df), messages_output_path
    )
    logger.info(
        "Processed %d comments -> %s", len(comments_df), comments_output_path
    )
