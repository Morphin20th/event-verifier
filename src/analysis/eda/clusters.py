import json
import logging
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from statistics import median

from src.settings.logging_config import setup_logging
from src.settings.settings import settings

logger = logging.getLogger(__name__)


@dataclass
class TimestampStats:
    valid: int = 0
    missing: int = 0
    invalid: int = 0
    naive_dates: list[datetime] = field(default_factory=list)
    aware_dates: list[datetime] = field(default_factory=list)

    def record(self, raw_value: str | None) -> None:
        if not raw_value:
            self.missing += 1
            return

        dt = parse_datetime(raw_value)
        if dt is None:
            self.invalid += 1
            return

        self.valid += 1
        if dt.tzinfo is None:
            self.naive_dates.append(dt)
        else:
            self.aware_dates.append(dt)


@dataclass
class ClusterMetrics:
    total_files: int = 0
    valid_clusters: int = 0
    invalid_files: int = 0
    total_posts: int = 0
    declared_count_mismatches: int = 0

    post_timestamps: TimestampStats = field(default_factory=TimestampStats)
    cluster_timestamps: TimestampStats = field(default_factory=TimestampStats)

    delays: list[float] = field(default_factory=list)
    post_counts: list[int] = field(default_factory=list)
    channel_counts: list[int] = field(default_factory=list)
    channels: Counter[str] = field(default_factory=Counter)
    links: Counter[str] = field(default_factory=Counter)


def parse_datetime(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError:
        return None


def load_cluster_files(directory: Path) -> list[Path]:
    if not directory.exists():
        raise FileNotFoundError(f"Clusters directory not found: {directory}")
    return sorted(directory.glob("*.json"))


def print_timestamp_statistics(title: str, stats: TimestampStats) -> None:
    print(f"\n=== {title} ===")
    print(
        f"Valid: {stats.valid:,} | Missing: {stats.missing:,} | Invalid: {stats.invalid:,}"
    )
    print(
        f"Without timezone: {len(stats.naive_dates):,} | With timezone: {len(stats.aware_dates):,}"
    )

    if stats.naive_dates:
        print(
            f"Range (naive): {min(stats.naive_dates)} .. {max(stats.naive_dates)}"
        )
    if stats.aware_dates:
        print(
            f"Range (aware): {min(stats.aware_dates)} .. {max(stats.aware_dates)}"
        )


def print_report(m: ClusterMetrics) -> None:
    print("\n=== GENERAL STATISTICS ===")
    print(
        f"Cluster files: {m.total_files:,} | Valid: {m.valid_clusters:,} | Invalid: {m.invalid_files:,}"
    )
    print(f"Total posts in clusters: {m.total_posts:,}")

    print_timestamp_statistics("POST TIMESTAMPS", m.post_timestamps)
    print_timestamp_statistics("CLUSTER TIMESTAMPS", m.cluster_timestamps)

    print("\n=== DELAYS ===")
    print(f"Valid delays: {len(m.delays):,}")
    if m.delays:
        med = median(m.delays)
        mx = max(m.delays)
        print(
            f"Min: {min(m.delays):,.0f}s | Median: {med:,.0f}s ({med / 60:,.2f}m) | Max: {mx:,.0f}s ({mx / 3600:,.2f}h)"
        )

    print("\n=== CLUSTER SIZE & DIVERSITY ===")
    if m.post_counts:
        print(
            f"Min posts: {min(m.post_counts):,} | Median: {median(m.post_counts):,.1f} | Max: {max(m.post_counts):,}"
        )
        for count, clusters in sorted(Counter(m.post_counts).items()):
            print(f"  {count} posts: {clusters:,} clusters")
    if m.channel_counts:
        print(
            f"Unique channels per cluster — Median: {median(m.channel_counts):,.1f} | Max: {max(m.channel_counts):,}"
        )
    print(
        f"Clusters with post_count mismatch: {m.declared_count_mismatches:,}"
    )

    print("\n=== TOP CHANNELS ===")
    print(f"Unique channels: {len(m.channels):,}")
    for channel, count in m.channels.most_common(20):
        print(f"  {channel}: {count:,}")

    print("\n=== LINKS ===")
    repeated = sum(c > 1 for c in m.links.values())
    excess = sum(c - 1 for c in m.links.values() if c > 1)
    print(
        f"Unique: {len(m.links):,} | Repeated: {repeated:,} | Excess occurrences: {excess:,}"
    )


def analyze_clusters(directory: Path) -> ClusterMetrics:
    files = load_cluster_files(directory)
    metrics = ClusterMetrics(total_files=len(files))

    if not files:
        logger.warning("No cluster JSON files found in %s", directory)
        return metrics

    for file_path in files:
        try:
            with file_path.open(encoding="utf-8") as file:
                cluster = json.load(file)
        except (json.JSONDecodeError, OSError) as error:
            logger.warning("Cannot read %s: %s", file_path.name, error)
            metrics.invalid_files += 1
            continue

        if not isinstance(cluster, dict):
            logger.warning("Invalid cluster structure: %s", file_path.name)
            metrics.invalid_files += 1
            continue

        metrics.valid_clusters += 1
        metrics.cluster_timestamps.record(cluster.get("published_at"))

        posts = cluster.get("posts", [])
        if not isinstance(posts, list):
            logger.warning("Invalid posts field in %s", file_path.name)
            posts = []

        metrics.total_posts += len(posts)
        metrics.post_counts.append(len(posts))

        declared_count = cluster.get("post_count")
        if isinstance(declared_count, int) and declared_count != len(posts):
            metrics.declared_count_mismatches += 1

        cluster_channels: set[str] = set()
        for post in posts:
            if not isinstance(post, dict):
                continue

            if (
                isinstance(channel := post.get("channel_name"), str)
                and channel
            ):
                metrics.channels[channel] += 1
                cluster_channels.add(channel)

            if isinstance(link := post.get("link"), str) and link:
                metrics.links[link] += 1

            metrics.post_timestamps.record(post.get("published_at"))

            delay = post.get("delay_seconds")
            if isinstance(delay, (int, float)) and not isinstance(delay, bool):
                metrics.delays.append(delay)

        metrics.channel_counts.append(len(cluster_channels))

    return metrics


def main() -> None:
    setup_logging()
    logger.info("Analyzing clusters from %s", settings.clusters_dir)
    metrics = analyze_clusters(settings.clusters_dir)
    print_report(metrics)


if __name__ == "__main__":
    main()
