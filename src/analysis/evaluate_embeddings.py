import csv
import json
import random
from datetime import datetime, timezone

import numpy as np
import torch
from sentence_transformers import SentenceTransformer

from src.preprocessing.text_cleaner import clean_text
from src.settings.settings import settings


def extract_text(post: dict) -> str:
    """Extract and clean post text from supported dataset fields."""
    for key in ("text", "post_text_redacted", "post_text"):
        value = post.get(key)
        if isinstance(value, str) and value.strip():
            return clean_text(value)
    return ""


def parse_datetime(value: str | None) -> datetime | None:
    """Parse ISO datetime and normalize it to UTC."""
    if not value:
        return None

    try:
        date = datetime.fromisoformat(value)
    except (ValueError, TypeError):
        return None

    if date.tzinfo is None:
        date = date.replace(tzinfo=timezone.utc)

    return date.astimezone(timezone.utc)


def load_clusters() -> list[dict]:
    """Load a reproducible random sample of clusters."""
    files = list(settings.clusters_dir.glob("*.json"))
    random.Random(settings.experiment_random_seed).shuffle(files)

    clusters = []

    for file_path in files:
        if len(clusters) >= settings.experiment_clusters_limit:
            break

        try:
            data = json.loads(file_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue

        posts = data.get("posts", [])
        unique_posts = []
        seen_texts = set()

        for post in posts:
            if not isinstance(post, dict):
                continue

            text = extract_text(post)

            if not text or text in seen_texts:
                continue

            seen_texts.add(text)

            unique_posts.append(
                {
                    "text": text,
                    "published_at": post.get("published_at"),
                    "channel": post.get("channel_name")
                    or post.get("channel")
                    or "",
                }
            )

            if len(unique_posts) >= settings.experiment_posts_per_cluster:
                break

        if len(unique_posts) >= 2:
            clusters.append(
                {
                    "cluster_id": data.get("cluster_id", file_path.stem),
                    "posts": unique_posts,
                }
            )

    return clusters


def save_error_examples(
    pairs: list[tuple],
    texts: list[str],
    cluster_ids: list[str],
    published_dates: list[str | None],
    channels: list[str],
    limit_per_category: int = 10,
) -> None:
    """Export top cross-cluster error cases (templates vs close-in-time) for thesis analysis."""
    output_path = settings.experiment_review_csv_path
    seen_cluster_pairs: set[tuple[str, str]] = set()
    categories: dict[str, list[dict]] = {
        "close_in_time_fp": [],
        "template_repeat_fp": [],
    }

    for score, gap_hours, i, j in sorted(pairs, key=lambda x: (-x[0], x[1])):
        c_pair = tuple(sorted((cluster_ids[i], cluster_ids[j])))
        if c_pair in seen_cluster_pairs:
            continue

        if (
            score >= settings.experiment_review_similarity_threshold
            and gap_hours <= settings.experiment_review_time_window_hours
            and len(categories["close_in_time_fp"]) < limit_per_category
        ):
            cat = "close_in_time_fp"
        elif (
            score >= settings.experiment_template_similarity_threshold
            and gap_hours > 24
            and len(categories["template_repeat_fp"]) < limit_per_category
        ):
            cat = "template_repeat_fp"
        else:
            continue

        seen_cluster_pairs.add(c_pair)
        categories[cat].append(
            {
                "category": cat,
                "similarity": round(score, 4),
                "time_gap_hours": round(gap_hours, 2),
                "same_channel": channels[i] == channels[j],
                "channel_a": channels[i],
                "channel_b": channels[j],
                "date_a": published_dates[i],
                "date_b": published_dates[j],
                "text_a": texts[i][:300],
                "text_b": texts[j][:300],
            }
        )

    rows = categories["close_in_time_fp"] + categories["template_repeat_fp"]
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8-sig", newline="") as f:
        if rows:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    print(f"\nSaved {len(rows)} representative error cases to {output_path}")


def generate_embeddings(texts: list[str]) -> tuple[np.ndarray, str]:
    """Generate normalized E5 embeddings."""
    device = "cuda" if torch.cuda.is_available() else "cpu"

    token = settings.hf_token.get_secret_value() if settings.hf_token else None

    model = SentenceTransformer(
        settings.embedding_model_name,
        device=device,
        token=token,
    )

    embeddings = model.encode(
        [f"passage: {text}" for text in texts],
        batch_size=settings.embedding_batch_size,
        convert_to_numpy=True,
        normalize_embeddings=True,
        show_progress_bar=True,
    )

    return embeddings, device


def collect_pairs(
    similarities: np.ndarray,
    cluster_ids: list[str],
    published_dates: list[str | None],
) -> tuple[list[tuple], list[tuple]]:
    """Collect valid same-cluster and cross-cluster pairs.

    Pair format: (similarity, time_gap_hours, index_a, index_b).
    """
    parsed_dates = [parse_datetime(value) for value in published_dates]

    same_cluster_pairs = []
    cross_cluster_pairs = []

    for i in range(len(cluster_ids)):
        dt_i = parsed_dates[i]
        if dt_i is None:
            continue

        for j in range(i + 1, len(cluster_ids)):
            dt_j = parsed_dates[j]
            if dt_j is None:
                continue

            gap_hours = abs((dt_i - dt_j).total_seconds()) / 3600

            pair = (
                float(similarities[i, j]),
                gap_hours,
                i,
                j,
            )

            if cluster_ids[i] == cluster_ids[j]:
                same_cluster_pairs.append(pair)
            else:
                cross_cluster_pairs.append(pair)

    return same_cluster_pairs, cross_cluster_pairs


def describe_scores(name: str, scores: list[float]) -> None:
    values = np.asarray(scores)

    if len(values) == 0:
        print(f"\n{name}: no pairs")
        return

    print(f"\n{name}: {len(values)} pairs")
    print(f"  Mean:   {values.mean():.4f}")
    print(f"  Median: {np.median(values):.4f}")
    print(f"  Min:    {values.min():.4f}")
    print(f"  P10:    {np.percentile(values, 10):.4f}")
    print(f"  P90:    {np.percentile(values, 90):.4f}")
    print(f"  Max:    {values.max():.4f}")


def show_top_cross_cluster_pairs(
    pairs: list[tuple],
    texts: list[str],
    cluster_ids: list[str],
    published_dates: list[str | None],
) -> None:
    pairs = sorted(pairs, key=lambda pair: pair[0], reverse=True)
    limit = settings.experiment_top_pairs_limit

    print(f"\nTop {limit} pairs from different clusters:")

    for score, gap_hours, i, j in pairs[:limit]:
        print(f"\nSimilarity: {score:.4f}")
        print(f"Time difference: {gap_hours:.2f} hours")
        print(f"Cluster A: {cluster_ids[i]}")
        print(f"Date A: {published_dates[i]}")
        print(f"Text A: {texts[i][:250]}")
        print(f"Cluster B: {cluster_ids[j]}")
        print(f"Date B: {published_dates[j]}")
        print(f"Text B: {texts[j][:250]}")
        print("-" * 80)


def analyze_temporal_similarity(pairs: list[tuple]) -> None:
    print("\nTemporal analysis of cross-cluster pairs")

    for threshold in settings.similarity_thresholds:
        selected = [gap for score, gap, _, _ in pairs if score >= threshold]

        print(f"\nSimilarity >= {threshold:.2f}")
        print(f"Total pairs: {len(selected)}")

        for hours in settings.time_windows_hours:
            count = sum(gap <= hours for gap in selected)
            percentage = count / len(selected) * 100 if selected else 0

            print(
                f"  Within {hours:>2} hours: {count:>5} ({percentage:5.1f}%)"
            )


def analyze_positive_temporal_gaps(pairs: list[tuple]) -> None:
    gaps = [gap for _, gap, _, _ in pairs]

    print("\nWithin-cluster temporal analysis")
    print(f"Total pairs: {len(gaps)}")

    if not gaps:
        return

    print(f"Median gap: {np.median(gaps):.2f} hours")
    print(f"90th percentile: {np.percentile(gaps, 90):.2f} hours")

    for hours in settings.time_windows_hours:
        count = sum(gap <= hours for gap in gaps)
        percentage = count / len(gaps) * 100

        print(f"  Within {hours:>2} hours: {count:>5} ({percentage:5.1f}%)")


def evaluate_combined_rule(
    same_cluster_pairs: list[tuple],
    cross_cluster_pairs: list[tuple],
) -> None:
    print("\nCombined similarity + temporal evaluation")

    for threshold in settings.similarity_thresholds:
        for window in settings.time_windows_hours:
            tp = sum(
                score >= threshold and gap <= window
                for score, gap, _, _ in same_cluster_pairs
            )

            fp = sum(
                score >= threshold and gap <= window
                for score, gap, _, _ in cross_cluster_pairs
            )

            fn = len(same_cluster_pairs) - tp
            tn = len(cross_cluster_pairs) - fp

            precision = tp / (tp + fp) if tp + fp else 0
            recall = tp / (tp + fn) if tp + fn else 0

            f1 = (
                2 * precision * recall / (precision + recall)
                if precision + recall
                else 0
            )

            print(
                f"Similarity >= {threshold:.2f}, "
                f"window <= {window:>2}h | "
                f"TP={tp:>4} FP={fp:>5} "
                f"FN={fn:>4} TN={tn:>7} | "
                f"Precision={precision:.3f} "
                f"Recall={recall:.3f} "
                f"F1={f1:.3f}"
            )


def main() -> None:
    clusters = load_clusters()

    if len(clusters) < 2:
        raise RuntimeError("Not enough clusters with multiple text posts")

    texts = []
    cluster_ids = []
    published_dates = []
    channels = []

    for cluster in clusters:
        for post in cluster["posts"]:
            texts.append(post["text"])
            cluster_ids.append(cluster["cluster_id"])
            published_dates.append(post["published_at"])
            channels.append(post["channel"])

    print(f"Clusters: {len(clusters)}")
    print(f"Posts: {len(texts)}")

    embeddings, device = generate_embeddings(texts)
    similarities = embeddings @ embeddings.T

    same_pairs, cross_pairs = collect_pairs(
        similarities=similarities,
        cluster_ids=cluster_ids,
        published_dates=published_dates,
    )

    rng = random.Random(settings.experiment_random_seed)
    negative_sample_size = min(
        settings.experiment_negative_pairs_limit,
        len(cross_pairs),
    )
    negative_sample = rng.sample(cross_pairs, negative_sample_size)

    describe_scores(
        "Same cluster",
        [score for score, _, _, _ in same_pairs],
    )
    describe_scores(
        "Different clusters",
        [score for score, _, _, _ in negative_sample],
    )

    print(f"\nDevice: {device}")
    print(f"Embedding dimension: {embeddings.shape[1]}")
    print(f"Same-cluster pairs: {len(same_pairs)}")
    print(f"Cross-cluster pairs: {len(cross_pairs)}")

    show_top_cross_cluster_pairs(
        pairs=cross_pairs,
        texts=texts,
        cluster_ids=cluster_ids,
        published_dates=published_dates,
    )

    analyze_temporal_similarity(cross_pairs)
    analyze_positive_temporal_gaps(same_pairs)

    evaluate_combined_rule(
        same_cluster_pairs=same_pairs,
        cross_cluster_pairs=cross_pairs,
    )
    save_error_examples(
        pairs=cross_pairs,
        texts=texts,
        cluster_ids=cluster_ids,
        published_dates=published_dates,
        channels=channels,
    )


if __name__ == "__main__":
    main()
