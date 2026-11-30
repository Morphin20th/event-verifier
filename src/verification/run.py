import logging

from src.settings.logging_config import setup_logging
from src.models.domain import EventCluster, VerificationResult
from src.nlp.feature_extractor import FeatureExtractor
from src.settings.settings import settings
from src.storage.repositories import EventRepository, MessageRepository
from src.verification.clusterer import EventClusterer
from src.verification.verifier import EventVerifier

logger = logging.getLogger(__name__)


def print_event_card(
    index: int, cluster: EventCluster, res: VerificationResult
) -> None:
    status_label = (
        "CONFIRMED"
        if res.is_verified
        else f"UNCONFIRMED ({res.confirmation_status})"
    )
    locs = (
        ", ".join(
            l.removeprefix("loc:")
            for l in sorted(cluster.aggregated_features.locations)
        )
        or "—"
    )
    ents = (
        ", ".join(
            e.removeprefix("ent:")
            for e in sorted(cluster.aggregated_features.entities)[:8]
        )
        or "—"
    )

    print(f"\n{'=' * 72}")
    print(
        f"Information Event #{index} | {status_label} (V = {res.verification_score:.3f})"
    )
    print(f"Description: {cluster.description[:220]}")
    print(
        f"Messages: {res.posts_count} | Independent sources: {res.unique_channels_count} | "
        f"Window: {cluster.first_seen_date} .. {cluster.last_seen_date}"
    )
    print(f"Origin source: {cluster.origin_source}")
    print(f"Locations: {locs} | Entities: {ents}")
    print("Source chronology:")
    for step, m in enumerate(cluster.members[:5], start=1):
        role = (
            "Origin"
            if m.is_origin
            else f"Confirmation (sim={m.similarity_score:.3f})"
        )
        print(
            f"""  {step}. [{m.message.pub_date}] {m.message.source} [{role}]: {m.message.text[:130]}..."""
        )


def main() -> None:
    setup_logging()

    msg_repo = MessageRepository()
    event_repo = EventRepository()
    extractor = FeatureExtractor()
    clusterer = EventClusterer(
        extractor=extractor, window_days=settings.event_window_days
    )
    verifier = EventVerifier(
        min_channels=settings.min_channels_for_verification
    )

    event_repo.recreate_tables()

    logger.info("Fetching messages stream from PostgreSQL...")
    messages = msg_repo.fetch_chronological_stream(extractor)
    logger.info(
        "Loaded %d messages. Running hybrid event clustering...", len(messages)
    )

    clusters = clusterer.cluster_stream(messages)
    evaluated = [(c, verifier.evaluate(c)) for c in clusters]

    multi_post = [(c, r) for c, r in evaluated if r.posts_count >= 2]
    verified = [(c, r) for c, r in multi_post if r.is_verified]
    rejected = [(c, r) for c, r in multi_post if not r.is_verified]

    print("\n=== HYBRID EVENT DETECTION & VERIFICATION SUMMARY ===")
    print(f"Total messages processed:      {len(messages):,}")
    print(f"Total clusters (incl. single): {len(clusters):,}")
    print(f"Multi-post candidate events:   {len(multi_post):,}")
    print(f"Confirmed events:              {len(verified):,}")
    print(f"Unconfirmed / noise clusters:  {len(rejected):,}")

    event_repo.save_all(evaluated, min_posts=2)

    top_verified = sorted(
        verified,
        key=lambda x: (-x[1].verification_score, -x[1].unique_channels_count),
    )
    for idx, (cluster, res) in enumerate(top_verified[:3], start=1):
        print_event_card(idx, cluster, res)

    if rejected:
        print("\n--- Пример отклонённого кластера ---")
        print_event_card(999, rejected[0][0], rejected[0][1])


if __name__ == "__main__":
    main()
