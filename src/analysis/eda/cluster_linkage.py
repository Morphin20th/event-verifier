import json
import logging
from collections import Counter
from datetime import datetime, timezone

import pandas as pd

from src.settings.logging_config import setup_logging
from src.preprocessing.text_cleaner import clean_text
from src.settings.settings import settings

logger = logging.getLogger(__name__)


def parse_to_utc_date(value: str | None) -> pd.Timestamp | None:
    if not value or not isinstance(value, str):
        return None
    try:
        dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        else:
            dt = dt.astimezone(timezone.utc)
        return pd.Timestamp(dt).floor("D")
    except ValueError:
        return None


def inspect_schema_and_linkage() -> None:
    clusters_dir = (
        settings.project_root / "telegram-news-ua-dataset" / "clusters"
    )
    files = sorted(clusters_dir.glob("*.json"))

    if not files:
        logger.warning("No cluster files found in %s", clusters_dir)
        return

    cluster_keys: Counter[str] = Counter()
    post_keys: Counter[str] = Counter()
    cluster_posts: list[dict] = []

    for file_path in files:
        with file_path.open(encoding="utf-8") as f:
            cluster = json.load(f)

        cluster_keys.update(cluster.keys())
        cluster_id = cluster.get("cluster_id") or file_path.stem

        for post in cluster.get("posts", []):
            if not isinstance(post, dict):
                continue
            post_keys.update(post.keys())

            raw_text = (
                post.get("text")
                or post.get("post_text_redacted")
                or post.get("post_text")
                or ""
            )
            cluster_posts.append(
                {
                    "cluster_id": cluster_id,
                    "channel": post.get("channel_name", ""),
                    "pub_date": parse_to_utc_date(post.get("published_at")),
                    "link": post.get("link", ""),
                    "clean_text": clean_text(raw_text),
                }
            )

    print("=== 1. CLUSTER JSON SCHEMA ===")
    print("Cluster-level keys:", dict(cluster_keys))
    print("Post-level keys:   ", dict(post_keys))

    sample_file = files[0]
    with sample_file.open(encoding="utf-8") as f:
        sample = json.load(f)
    print(f"\nSample cluster ({sample_file.name}):")
    print(json.dumps(sample, ensure_ascii=False, indent=2)[:1200])

    c_df = pd.DataFrame(cluster_posts)
    m_df = pd.read_parquet(settings.messages_parquet_path)
    m_df["pub_date"] = pd.to_datetime(m_df["published_at"], utc=True).dt.floor(
        "D"
    )

    print("\n=== 2. CHANNEL OVERLAP ===")
    c_channels = set(c_df["channel"].dropna()) - {""}
    m_channels = set(m_df["channel"].dropna())
    print(f"Channels in clusters: {len(c_channels)}")
    print(f"Channels in messages: {len(m_channels)}")
    print(f"Matched channels:     {len(c_channels & m_channels)}")
    if missing := c_channels - m_channels:
        print("Channels in clusters NOT in messages:", sorted(missing))

    print("\n=== 3. DATE RANGE OVERLAP ===")
    max_msg_date = m_df["pub_date"].max()
    in_range = c_df[c_df["pub_date"] <= max_msg_date].copy()
    print(f"Total cluster posts:              {len(c_df):,}")
    print(
        f"Posts within messages date range: {len(in_range):,} (<= {max_msg_date.date()})"
    )

    print("\n=== 4. RECORD LINKAGE (CHANNEL + DATE + TEXT) ===")
    has_text = in_range["clean_text"].str.len() > 0
    print(f"In-range cluster posts with text: {has_text.sum():,}")

    # Lookup by (channel, pub_date)
    msg_chan_dates = set(zip(m_df["channel"], m_df["pub_date"]))
    chan_date_match = [
        (ch, dt) in msg_chan_dates
        for ch, dt in zip(in_range["channel"], in_range["pub_date"])
    ]
    print(
        f"Matched by (channel, date):       {sum(chan_date_match):,} ({sum(chan_date_match) / len(in_range):.2%})"
    )

    if has_text.any():
        # Exact match on (channel, pub_date, clean_text)
        msg_exact = set(zip(m_df["channel"], m_df["pub_date"], m_df["text"]))
        exact_matches = [
            (ch, dt, txt) in msg_exact
            for ch, dt, txt in zip(
                in_range["channel"],
                in_range["pub_date"],
                in_range["clean_text"],
            )
        ]
        # Also check +-1 day window due to timezone/midnight rounding
        msg_texts_by_chan = (
            m_df.groupby("channel")["text"].apply(set).to_dict()
        )
        text_chan_matches = [
            txt in msg_texts_by_chan.get(ch, set())
            for ch, txt in zip(in_range["channel"], in_range["clean_text"])
        ]
        print(
            f"Exact match (channel+date+text):  {sum(exact_matches):,} ({sum(exact_matches) / len(in_range):.2%})"
        )
        print(
            f"Exact match (channel+text any dt):{sum(text_chan_matches):,} ({sum(text_chan_matches) / len(in_range):.2%})"
        )


def main() -> None:
    setup_logging()
    inspect_schema_and_linkage()


if __name__ == "__main__":
    main()
