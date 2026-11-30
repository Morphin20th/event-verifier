from datetime import datetime, timezone
from typing import Annotated

from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
)


def check_timestamp_ms(value: int) -> int:
    if value <= 0:
        raise ValueError("Timestamp must be positive")
    try:
        datetime.fromtimestamp(value / 1000, tz=timezone.utc)
    except (ValueError, OverflowError, OSError) as e:
        raise ValueError("Invalid Unix timestamp in milliseconds") from e
    return value


TimestampMs = Annotated[int, AfterValidator(check_timestamp_ms)]
NonEmptyStr = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1)
]


class BaseSchema(BaseModel):
    model_config = ConfigDict(extra="ignore")


class Comment(BaseSchema):
    user_name: str | None = None
    text: str
    time: TimestampMs


class Message(BaseSchema):
    channel: NonEmptyStr
    post_text_redacted: str
    comments: list[Comment] = Field(default_factory=list)
    date: TimestampMs
