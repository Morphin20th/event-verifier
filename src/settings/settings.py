from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


PROJECT_ROOT = Path(__file__).resolve().parents[2]


class BaseAppSettings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    project_root: Path = PROJECT_ROOT
    raw_data_dir: Path = PROJECT_ROOT / "telegram-news-ua-dataset" / "data"
    clusters_dir: Path = PROJECT_ROOT / "telegram-news-ua-dataset" / "clusters"
    processed_data_dir: Path = PROJECT_ROOT / "data" / "processed"
    messages_parquet_path: Path = processed_data_dir / "messages.parquet"
    comments_parquet_path: Path = processed_data_dir / "comments.parquet"
    schema_sql_path: Path = PROJECT_ROOT / "sql" / "schema.sql"
    log_level: str = "INFO"


class PostgresSettings(BaseAppSettings):
    postgres_db: str = "events"
    postgres_user: str = "postgres"
    postgres_password: str = "postgres"
    postgres_host: str = "localhost"
    postgres_port: int = 5432

    @property
    def database_url(self) -> str:
        return (
            f"postgresql://{self.postgres_user}:{self.postgres_password}"
            f"@{self.postgres_host}:{self.postgres_port}/{self.postgres_db}"
        )


class EmbeddingSettings(BaseAppSettings):
    hf_token: SecretStr | None = None
    embedding_model_name: str = "intfloat/multilingual-e5-base"
    embedding_batch_size: int = 128
    min_text_length: int = 25


class EvaluationSettings(EmbeddingSettings):
    experiment_clusters_limit: int = 300
    experiment_posts_per_cluster: int = 5
    experiment_negative_pairs_limit: int = 3000
    experiment_random_seed: int = 123
    experiment_top_pairs_limit: int = 15

    similarity_thresholds: tuple[float, ...] = (0.85, 0.90, 0.93, 0.95)
    time_windows_hours: tuple[int, ...] = (1, 6, 12, 24, 48, 72)

    experiment_review_csv_path: Path = (
        PROJECT_ROOT / "data" / "experiments" / "cross_cluster_review.csv"
    )
    experiment_review_similarity_threshold: float = 0.90
    experiment_review_time_window_hours: int = 1
    experiment_template_similarity_threshold: float = 0.95


class Settings(EvaluationSettings, PostgresSettings):
    # Event detection & verification defaults
    event_similarity_threshold: float = 0.93
    event_window_days: int = 1
    min_channels_for_verification: int = 2


settings = Settings()
