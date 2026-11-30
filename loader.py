from huggingface_hub import snapshot_download
from src.settings.settings import settings

snapshot_download(
    repo_id="aisbergpublicorganization/telegram-news-ua-dataset",
    repo_type="dataset",
    local_dir="./telegram-news-ua-dataset",
    token=settings.hf_token.get_secret_value() if settings.hf_token else None,
)
