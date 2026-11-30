from datetime import timedelta

import numpy as np

from src.models.domain import EventCluster, EventMember, MessageItem
from src.nlp.feature_extractor import FeatureExtractor


class EventClusterer:
    """Incremental sliding-window event clusterer using hybrid semantic + entity similarity."""

    def __init__(
        self,
        extractor: FeatureExtractor,
        embedding_candidate_threshold: float = 0.89,
        hybrid_match_threshold: float = 0.74,
        window_days: int = 1,
        location_conflict_penalty: float = 0.12,
    ) -> None:
        self.extractor = extractor
        self.embedding_candidate_threshold = embedding_candidate_threshold
        self.hybrid_match_threshold = hybrid_match_threshold
        self.window_days = window_days
        self.location_conflict_penalty = location_conflict_penalty

    def score_match(
        self, cluster: EventCluster, msg: MessageItem, emb_sim: float
    ) -> float:
        """Compute hybrid similarity score between an existing event cluster and a message."""
        ent_sim, loc_conflict = self.extractor.compute_entity_similarity(
            cluster.aggregated_features,
            msg.features,
        )
        lex_sim = self.extractor.token_jaccard(cluster.core_tokens, msg.tokens)
        penalty = self.location_conflict_penalty if loc_conflict else 0.0
        return 0.75 * emb_sim + 0.15 * ent_sim + 0.10 * lex_sim - penalty

    def cluster_stream(
        self, messages: list[MessageItem]
    ) -> list[EventCluster]:
        """Group chronologically ordered messages into event clusters."""
        all_clusters: list[EventCluster] = []
        active_clusters: list[EventCluster] = []

        for msg in messages:
            cutoff_date = msg.pub_date - timedelta(days=self.window_days)
            active_clusters = [
                c for c in active_clusters if c.event_date >= cutoff_date
            ]

            if not active_clusters:
                cluster = self._new_cluster(msg)
                all_clusters.append(cluster)
                active_clusters.append(cluster)
                continue

            centroids = np.stack([c.centroid for c in active_clusters])
            emb_sims = centroids @ msg.embedding
            candidate_indices = np.where(
                emb_sims >= self.embedding_candidate_threshold
            )[0]

            best_idx = -1
            best_hybrid = -1.0
            best_emb = -1.0

            for idx in candidate_indices:
                emb_sim = float(emb_sims[idx])
                hybrid_score = self.score_match(
                    active_clusters[idx], msg, emb_sim
                )
                if (
                    hybrid_score >= self.hybrid_match_threshold
                    and hybrid_score > best_hybrid
                ):
                    best_idx = int(idx)
                    best_hybrid = hybrid_score
                    best_emb = emb_sim

            if best_idx >= 0:
                active_clusters[best_idx].add_member(
                    msg, best_hybrid, best_emb
                )
            else:
                cluster = self._new_cluster(msg)
                all_clusters.append(cluster)
                active_clusters.append(cluster)

        return all_clusters

    @staticmethod
    def _new_cluster(msg: MessageItem) -> EventCluster:
        return EventCluster(
            event_date=msg.pub_date,
            centroid=msg.embedding.copy(),
            core_tokens=set(msg.tokens),
            aggregated_features=msg.features,
            members=[
                EventMember(
                    message=msg,
                    similarity_score=1.0,
                    emb_similarity=1.0,
                    is_origin=True,
                )
            ],
        )
