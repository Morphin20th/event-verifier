from datetime import datetime, timezone

from src.preprocessing.schemas import Message
from src.preprocessing.text_cleaner import clean_text


def timestamp_to_datetime(timestamp: int) -> datetime:
    return datetime.fromtimestamp(timestamp / 1000, tz=timezone.utc)


def normalize_message(
    message: Message,
    message_id: str,
) -> tuple[dict, list[dict]]:
    normalized_message = {
        "message_id": message_id,
        "channel": message.channel,
        "text": clean_text(message.post_text_redacted),
        "published_at": timestamp_to_datetime(message.date),
        "comments_count": len(message.comments),
    }

    normalized_comments = [
        {
            "message_id": message_id,
            "comment_index": index,
            "user_name": comment.user_name,
            "text": clean_text(comment.text),
            "published_at": timestamp_to_datetime(comment.time),
        }
        for index, comment in enumerate(message.comments)
    ]

    return normalized_message, normalized_comments
