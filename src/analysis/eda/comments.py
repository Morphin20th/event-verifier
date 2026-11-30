import pandas as pd

from src.settings.settings import settings


def load_comments() -> pd.DataFrame:
    return pd.read_parquet(settings.comments_parquet_path)


def load_messages() -> pd.DataFrame:
    return pd.read_parquet(settings.messages_parquet_path)


def print_general_statistics(df: pd.DataFrame) -> None:
    print("\n=== GENERAL STATISTICS ===")

    print(f"Total comments: {len(df):,}")
    print(f"Unique messages with comments: {df['message_id'].nunique():,}")

    print("\nColumns:")
    print(df.columns.tolist())

    print("\nData types:")
    print(df.dtypes.to_string())

    print("\nMissing values:")
    print(df.isna().sum().to_string())


def print_text_statistics(df: pd.DataFrame) -> None:
    print("\n=== TEXT STATISTICS ===")

    text = df["text"].fillna("").astype(str)
    lengths = text.str.len()

    empty = text.str.strip().eq("")

    print(f"Empty comments: {empty.sum():,} ({empty.mean():.2%})")
    print(f"Comments shorter than 20 chars: {(lengths < 20).sum():,}")
    print(f"Comments shorter than 50 chars: {(lengths < 50).sum():,}")

    non_empty_lengths = lengths[~empty]

    print("\nText length distribution (non-empty comments):")
    print(
        non_empty_lengths.describe(
            percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        ).to_string()
    )

    print("\nShortest non-empty comments:")
    examples = text[~empty].loc[non_empty_lengths.nsmallest(10).index]

    for example in examples:
        print(f"- {example[:200]}")


def print_date_statistics(df: pd.DataFrame) -> None:
    print("\n=== DATE STATISTICS ===")

    dates = pd.to_datetime(df["published_at"], utc=True)

    print(f"First comment: {dates.min()}")
    print(f"Last comment:  {dates.max()}")

    print("\nComments per month:")
    monthly = (
        dates.dt.tz_localize(None)
        .dt.to_period("M")
        .value_counts()
        .sort_index()
    )
    print(monthly.to_string())


def print_user_statistics(df: pd.DataFrame) -> None:
    print("\n=== USER STATISTICS ===")

    usernames = df["user_name"]

    missing = usernames.isna() | usernames.astype("string").str.strip().eq("")

    print(f"Comments with username: {(~missing).sum():,}")
    print(f"Comments without username: {missing.sum():,}")

    unique_users = usernames[~missing].nunique()

    print(f"Unique usernames: {unique_users:,}")

    print("\nMost frequent usernames:")
    print(usernames[~missing].value_counts().head(20).to_string())


def print_duplicate_statistics(df: pd.DataFrame) -> None:
    print("\n=== DUPLICATE STATISTICS ===")

    non_empty = df[df["text"].fillna("").str.strip().ne("")]

    duplicate_mask = non_empty["text"].duplicated(keep=False)
    duplicate_rows = non_empty[duplicate_mask]

    print(f"Comments with repeated text: {len(duplicate_rows):,}")
    print(f"Unique repeated texts: {duplicate_rows['text'].nunique():,}")


def print_comments_per_message_statistics(df: pd.DataFrame) -> None:
    print("\n=== COMMENTS PER MESSAGE ===")

    counts = df.groupby("message_id").size()

    print(f"Messages with comments: {len(counts):,}")

    print("\nComments per message distribution:")
    print(
        counts.describe(
            percentiles=[0.25, 0.50, 0.75, 0.90, 0.95, 0.99]
        ).to_string()
    )


def print_channel_statistics(comments: pd.DataFrame) -> None:
    print("\n=== COMMENTS BY CHANNEL ===")

    messages = load_messages()[["message_id", "channel"]]

    comments_with_channels = comments.merge(
        messages,
        on="message_id",
        how="left",
    )

    print(comments_with_channels["channel"].value_counts().to_string())


def main() -> None:
    df = load_comments()

    print_general_statistics(df)
    print_text_statistics(df)
    print_date_statistics(df)
    print_user_statistics(df)
    print_duplicate_statistics(df)
    print_comments_per_message_statistics(df)
    print_channel_statistics(df)


if __name__ == "__main__":
    main()
