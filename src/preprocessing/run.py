import logging

from src.preprocessing.pipeline import run_pipeline
from src.settings.settings import settings


from src.settings.logging_config import setup_logging


def main() -> None:
    setup_logging()
    run_pipeline(
        data_dir=settings.raw_data_dir,
        messages_output_path=settings.messages_parquet_path,
        comments_output_path=settings.comments_parquet_path,
    )


if __name__ == "__main__":
    main()
