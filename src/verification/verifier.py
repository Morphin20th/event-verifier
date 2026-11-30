import math
import re

from src.models.domain import EventCluster, VerificationResult
from src.nlp.dictionaries import MEDIA_NETWORK_MAP


class EventVerifier:
    """Evaluates cross-source confirmation score
    V(C) in [0, 1] for event clusters."""

    AD_MARKERS_RE = re.compile(
        r"(промокод|знижк[аиу]|розіграш|кешбек|замовити\s+зі\s+знижкою|"
        r"посилання\s+в\s+шапці|реклама|на\s+правах\s+реклами|мономаркет|monoмаркет|"
        r"переходь\s+за\s+посиланням|встигни\s+забрати)",
        re.IGNORECASE,
    )

    def __init__(
        self,
        min_channels: int = 2,
        verification_threshold: float = 0.50,
    ) -> None:
        self.min_channels = min_channels
        self.verification_threshold = verification_threshold

    @staticmethod
    def get_independent_source(source: str) -> str:
        return MEDIA_NETWORK_MAP.get(source, source)

    def evaluate(self, cluster: EventCluster) -> VerificationResult:
        """Compute cross-source confirmation
        metrics and verdict for a cluster."""
        posts_count = len(cluster.members)
        independent_sources = {
            self.get_independent_source(m.message.source)
            for m in cluster.members
        }
        unique_sources = len(independent_sources)

        if posts_count == 1 or unique_sources < self.min_channels:
            return VerificationResult(
                posts_count=posts_count,
                unique_channels_count=unique_sources,
                coherence_score=1.0,
                verification_score=0.0,
                confirmation_status="single_source",
                is_verified=False,
            )

        s_src = 1.0 - math.exp(-0.50 * (unique_sources - 1))

        hybrid_sims = [m.similarity_score for m in cluster.members[1:]]
        mean_hybrid = (
            sum(hybrid_sims) / len(hybrid_sims) if hybrid_sims else 1.0
        )

        emb_sims = [m.emb_similarity for m in cluster.members[1:]]
        mean_emb = sum(emb_sims) / len(emb_sims) if emb_sims else 1.0

        sync_penalty = 0.0
        if posts_count >= 4 and mean_emb > 0.975:
            sync_penalty = ((mean_emb - 0.975) / 0.025) * 0.35

        norm_sim = max(0.0, min(1.0, (mean_hybrid - 0.65) / 0.35))
        s_sem = max(0.0, min(1.0, norm_sim - sync_penalty))

        total_unique_commenters = sum(
            m.message.unique_commenters for m in cluster.members
        )
        s_comm = min(
            1.0, math.log1p(total_unique_commenters) / math.log1p(250)
        )

        ad_hits = sum(
            1
            for m in cluster.members
            if self.AD_MARKERS_RE.search(m.message.text)
        )
        p_ad = ad_hits / posts_count

        raw_score = 0.50 * s_src + 0.30 * s_sem + 0.20 * s_comm - 0.50 * p_ad
        score = round(max(0.0, min(1.0, raw_score)), 4)
        is_verified = score >= self.verification_threshold

        return VerificationResult(
            posts_count=posts_count,
            unique_channels_count=unique_sources,
            coherence_score=round(mean_hybrid, 4),
            verification_score=score,
            confirmation_status="confirmed"
            if is_verified
            else "low_confidence",
            is_verified=is_verified,
        )
