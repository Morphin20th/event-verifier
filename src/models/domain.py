from dataclasses import dataclass, field
from datetime import date

import numpy as np


@dataclass(frozen=True)
class ExtractedFeatures:
    locations: frozenset[str]
    entities: frozenset[str]
    objects: frozenset[str]
    numbers: frozenset[str]

    @property
    def all_markers(self) -> frozenset[str]:
        return self.locations | self.entities | self.objects | self.numbers


@dataclass
class MessageItem:
    message_id: str
    source: str
    text: str
    pub_date: date
    comments_count: int
    unique_commenters: int
    avg_comment_len: float
    embedding: np.ndarray
    tokens: set[str] = field(default_factory=set)
    features: ExtractedFeatures = field(
        default_factory=lambda: ExtractedFeatures(
            frozenset(), frozenset(), frozenset(), frozenset()
        )
    )


@dataclass
class EventMember:
    message: MessageItem
    similarity_score: float
    emb_similarity: float
    is_origin: bool


@dataclass
class EventCluster:
    event_date: date
    centroid: np.ndarray
    core_tokens: set[str]
    aggregated_features: ExtractedFeatures
    members: list[EventMember] = field(default_factory=list)

    @property
    def description(self) -> str:
        return self.members[0].message.text

    @property
    def origin_source(self) -> str:
        return self.members[0].message.source

    @property
    def first_seen_date(self) -> date:
        return self.members[0].message.pub_date

    @property
    def last_seen_date(self) -> date:
        return self.members[-1].message.pub_date

    def add_member(
        self, msg: MessageItem, similarity: float, emb_similarity: float
    ) -> None:
        self.members.append(
            EventMember(
                message=msg,
                similarity_score=similarity,
                emb_similarity=emb_similarity,
                is_origin=False,
            )
        )
        # Update L2-normalized centroid
        vectors = np.stack([m.message.embedding for m in self.members])
        mean_vec = vectors.mean(axis=0)
        norm = np.linalg.norm(mean_vec)
        if norm > 0:
            self.centroid = mean_vec / norm

        # Merge core tokens & extracted entities/locations
        self.core_tokens = self.core_tokens | msg.tokens
        self.aggregated_features = ExtractedFeatures(
            locations=self.aggregated_features.locations
            | msg.features.locations,
            entities=self.aggregated_features.entities | msg.features.entities,
            objects=self.aggregated_features.objects | msg.features.objects,
            numbers=self.aggregated_features.numbers | msg.features.numbers,
        )


@dataclass
class VerificationResult:
    posts_count: int
    unique_channels_count: int
    coherence_score: float
    verification_score: float
    confirmation_status: str
    is_verified: bool
