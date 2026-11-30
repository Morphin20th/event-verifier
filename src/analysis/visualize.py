import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.settings.logging_config import setup_logging
from src.storage.repositories import EventRepository

logger = logging.getLogger(__name__)

FIGURES_DIR = Path("data/figures")


def setup_plot_style() -> None:
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.25)
    plt.rcParams["figure.dpi"] = 300
    plt.rcParams["savefig.dpi"] = 300
    plt.rcParams["savefig.bbox"] = "tight"


def plot_benchmark_comparison(output_dir: Path) -> None:
    """Plot Baseline vs Hybrid method clustering quality metrics."""
    data = pd.DataFrame(
        [
            {
                "Metric": "Precision",
                "Method": "Baseline (Pure E5 ≥ 0.93)",
                "Score": 0.289,
            },
            {
                "Metric": "Precision",
                "Method": "Hybrid (E5 + Entities + Locs)",
                "Score": 0.536,
            },
            {
                "Metric": "Recall",
                "Method": "Baseline (Pure E5 ≥ 0.93)",
                "Score": 0.640,
            },
            {
                "Metric": "Recall",
                "Method": "Hybrid (E5 + Entities + Locs)",
                "Score": 0.665,
            },
            {
                "Metric": "F1-score",
                "Method": "Baseline (Pure E5 ≥ 0.93)",
                "Score": 0.398,
            },
            {
                "Metric": "F1-score",
                "Method": "Hybrid (E5 + Entities + Locs)",
                "Score": 0.593,
            },
            {
                "Metric": "ARI",
                "Method": "Baseline (Pure E5 ≥ 0.93)",
                "Score": 0.398,
            },
            {
                "Metric": "ARI",
                "Method": "Hybrid (E5 + Entities + Locs)",
                "Score": 0.593,
            },
            {
                "Metric": "NMI",
                "Method": "Baseline (Pure E5 ≥ 0.93)",
                "Score": 0.929,
            },
            {
                "Metric": "NMI",
                "Method": "Hybrid (E5 + Entities + Locs)",
                "Score": 0.938,
            },
        ]
    )

    fig, ax = plt.subplots(figsize=(9, 5))
    palette = ["#95a5a6", "#2b5c8f"]
    sns.barplot(
        data=data, x="Metric", y="Score", hue="Method", palette=palette, ax=ax
    )

    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", padding=3, fontsize=9.5)

    ax.set_ylim(0, 1.08)
    ax.set_xlabel("")
    ax.set_ylabel("Metric Value")
    ax.set_title("Clustering Quality Comparison: Baseline vs. Hybrid Method")
    ax.legend(title="", loc="upper left", frameon=True)

    out_path = output_dir / "benchmark_comparison.png"
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_verification_distribution(df: pd.DataFrame, output_dir: Path) -> None:
    """Plot distribution of confirmation index V(C) across multi-post events."""
    fig, ax = plt.subplots(figsize=(9, 5))

    sns.histplot(
        data=df,
        x="verification_score",
        hue="confirmation_status",
        bins=40,
        palette={
            "confirmed": "#2e7d32",
            "low_confidence": "#ef6c00",
            "single_source": "#9e9e9e",
        },
        alpha=0.75,
        edgecolor="white",
        ax=ax,
        legend=True
    )
    ax.axvline(
        0.50,
        color="#111111",
        linestyle="--",
        linewidth=1.6,
        label="Threshold V(C) = 0.50",
    )

    ax.set_xlabel("Confirmation Index V(C)")
    ax.set_ylabel("Number of Candidate Events")
    ax.set_title("Distribution of Event Confirmation Index V(C)")
    ax.legend(title="Status", frameon=True)

    out_path = output_dir / "verification_score_distribution.png"
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_sources_vs_verification(df: pd.DataFrame, output_dir: Path) -> None:
    """Plot V(C) distribution across independent source counts."""
    plot_df = df.copy()
    plot_df["sources_bucket"] = np.where(
        plot_df["unique_channels_count"] >= 8,
        "8+",
        plot_df["unique_channels_count"].astype(str),
    )
    order = ["1", "2", "3", "4", "5", "6", "7", "8+"]
    order = [o for o in order if o in set(plot_df["sources_bucket"])]

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.boxplot(
        data=plot_df,
        x="sources_bucket",
        y="verification_score",
        order=order,
        color="#4a7bb7",
        width=0.55,
        fliersize=1.5,
        ax=ax,
    )
    ax.axhline(
        0.50,
        color="#c62828",
        linestyle="--",
        linewidth=1.4,
        label="Confirmation Threshold (0.50)",
    )

    ax.set_xlabel("Independent Sources Count")
    ax.set_ylabel("Confirmation Index V(C)")
    ax.set_title(
        "Impact of Independent Source Count on Confirmation Score V(C)"
    )
    ax.legend(loc="lower right", frameon=True)

    out_path = output_dir / "sources_vs_verification.png"
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved %s", out_path)


def plot_top_locations(
    df: pd.DataFrame, output_dir: Path, top_n: int = 12
) -> None:
    """Plot top geographic locations by confirmed event count."""
    confirmed = df[df["is_verified"]].copy()
    exploded = confirmed.explode("locations").dropna(subset=["locations"])
    exploded = exploded[exploded["locations"].str.len() > 0]

    counts = exploded["locations"].value_counts().head(top_n).reset_index()
    counts.columns = ["Location", "Events"]
    counts["Location"] = counts["Location"].str.capitalize()

    fig, ax = plt.subplots(figsize=(9, 5))
    sns.barplot(data=counts, x="Events", y="Location", color="#2b5c8f", ax=ax)

    for container in ax.containers:
        ax.bar_label(container, padding=4, fontsize=9.5)

    ax.set_xlim(0, counts["Events"].max() * 1.12)
    ax.set_xlabel("Confirmed Events Count")
    ax.set_ylabel("")
    ax.set_title(f"Top-{top_n} Normalized Locations in Confirmed Events")

    out_path = output_dir / "top_locations_events.png"
    fig.savefig(out_path)
    plt.close(fig)
    logger.info("Saved %s", out_path)


def main() -> None:
    setup_logging()
    setup_plot_style()
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    df = EventRepository().fetch_events_for_analysis(min_posts=2)
    logger.info("Loaded %d multi-post events for plotting.", len(df))

    plot_benchmark_comparison(FIGURES_DIR)
    plot_verification_distribution(df, FIGURES_DIR)
    plot_sources_vs_verification(df, FIGURES_DIR)
    plot_top_locations(df, FIGURES_DIR)


if __name__ == "__main__":
    main()
