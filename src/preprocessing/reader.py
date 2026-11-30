import json
import logging
from collections.abc import Iterator
from pathlib import Path

from pydantic import ValidationError

from src.preprocessing.schemas import Message

logger = logging.getLogger(__name__)


def read_messages(data_dir: Path) -> Iterator[tuple[str, Message]]:
    """Read and validate messages from all JSONL files."""
    files = sorted(data_dir.glob("*.jsonl"))

    if not files:
        logger.warning("No JSONL files found in %s", data_dir)
        return

    for file_path in files:
        logger.info("Reading %s", file_path.name)

        with file_path.open(encoding="utf-8") as file:
            for line_number, line in enumerate(file, start=1):
                if not line.strip():
                    continue

                try:
                    record = json.loads(line)
                    message = Message.model_validate(record)
                except (json.JSONDecodeError, ValidationError) as error:
                    logger.warning(
                        "Invalid record in %s:%d: %s",
                        file_path.name,
                        line_number,
                        error,
                    )
                    continue

                yield f"{file_path.stem}:{line_number}", message
