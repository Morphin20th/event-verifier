from collections import Counter

import pandas as pd

from src.settings.settings import settings


def load_messages() -> pd.DataFrame:
    return pd.read_parquet(settings.messages_parquet_path)


def print_general_statistics(df: pd.DataFrame) -> None:
    print("\n=== GENERAL STATISTICS ===")
    print(f"Total messages: {len(df):,}")
    print(f"Unique channels: {df['channel'].nunique():,}")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isna().sum().to_string())


def print_channel_statistics(df: pd.DataFrame) -> None:
    print("\n=== CHANNEL STATISTICS ===")

    counts = df["channel"].value_counts()

    print(f"Total channels: {len(counts):,}")
    print("\nMessages per channel:")
    print(counts.to_string())

    print("\nDescriptive statistics:")
    print(counts.describe().to_string())


def print_date_statistics(df: pd.DataFrame) -> None:
    print("\n=== DATE STATISTICS ===")

    dates = pd.to_datetime(df["published_at"], utc=True)

    print(f"First message: {dates.min()}")
    print(f"Last message:  {dates.max()}")

    print("\nMessages per month:")
    monthly = (
        dates.dt.tz_localize(None)
        .dt.to_period("M")
        .value_counts()
        .sort_index()
    )
    print(monthly.to_string())

    print("\nTimestamp precision:")
    print(
        "Messages at 00:00:00:",
        f"{(dates.dt.time == pd.Timestamp('00:00:00').time()).sum():,}",
    )


def print_text_statistics(df: pd.DataFrame) -> None:
    print("\n=== TEXT STATISTICS ===")

    text = df["text"].fillna("").astype(str)
    lengths = text.str.len()

    empty = text.str.strip().eq("")
    short_20 = lengths < 20
    short_50 = lengths < 50

    print(f"Empty messages: {empty.sum():,} ({empty.mean():.2%})")
    print(
        f"Messages shorter than 20 chars: {short_20.sum():,} ({short_20.mean():.2%})"
    )
    print(
        f"Messages shorter than 50 chars: {short_50.sum():,} ({short_50.mean():.2%})"
    )

    non_empty_lengths = lengths[~empty]

    print("\nText length distribution (non-empty messages):")
    print(
        non_empty_lengths.describe(
            percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        ).to_string()
    )

    print("\nShortest non-empty messages:")
    examples = text[~empty].loc[non_empty_lengths.nsmallest(10).index]

    for example in examples:
        print(f"- {example[:200]}")


def print_duplicate_statistics(df: pd.DataFrame) -> None:
    print("\n=== DUPLICATE STATISTICS ===")

    non_empty = df[df["text"].fillna("").str.strip().ne("")].copy()

    duplicate_mask = non_empty["text"].duplicated(keep=False)
    duplicate_rows = non_empty[duplicate_mask]

    repeated_texts = duplicate_rows["text"].nunique()

    print(f"Messages with repeated text: {len(duplicate_rows):,}")
    print(f"Unique repeated texts: {repeated_texts:,}")

    channel_counts = duplicate_rows.groupby("text")["channel"].nunique()

    same_channel = (channel_counts == 1).sum()
    multiple_channels = (channel_counts > 1).sum()

    print(f"Repeated texts within one channel: {same_channel:,}")
    print(f"Repeated texts across channels: {multiple_channels:,}")

    print("\nExamples of texts published by multiple channels:")
    cross_channel_texts = channel_counts[channel_counts > 1].head(5).index

    for text in cross_channel_texts:
        rows = non_empty[non_empty["text"] == text]

        print(f"\nText: {text[:200]}")
        print("Channels:", ", ".join(rows["channel"].unique()))


def print_comment_count_statistics(df: pd.DataFrame) -> None:
    print("\n=== COMMENTS PER MESSAGE ===")

    counts = df["comments_count"]

    print(f"Messages with comments: {(counts > 0).sum():,}")
    print(f"Messages without comments: {(counts == 0).sum():,}")

    print("\nComment count distribution:")
    print(
        counts.describe(
            percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        ).to_string()
    )


def main() -> None:
    df = load_messages()

    print_general_statistics(df)
    print_channel_statistics(df)
    print_date_statistics(df)
    print_text_statistics(df)
    print_duplicate_statistics(df)
    print_comment_count_statistics(df)


if __name__ == "__main__":
    main()
