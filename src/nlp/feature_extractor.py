import re

from src.models.domain import ExtractedFeatures
from src.nlp.dictionaries import (
    CAP_STOPWORDS,
    CHANNEL_NOISE_PREFIXES,
    EVENT_OBJECTS,
    LOCATION_ROOTS,
    STOPWORDS,
)


class FeatureExtractor:
    """Extracts normalized locations, named entities, domain objects, and key tokens."""

    WORD_RE = re.compile(r"[А-ЯІЇЄҐA-Zа-яіїєґa-z0-9ʼ'-]{2,}")
    TOKEN_RE = re.compile(r"[а-яіїєґa-z0-9]{3,}", re.IGNORECASE)
    SENTENCE_SPLIT_RE = re.compile(r"[.!?…\n]+")
    NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\b")

    def extract(self, text: str) -> ExtractedFeatures:
        """Extract structured semantic/geographic markers from raw message text."""
        locations: set[str] = set()
        entities: set[str] = set()
        objects: set[str] = set()
        numbers: set[str] = {f"num:{m}" for m in self.NUMBER_RE.findall(text)}

        # 1. Locations and domain objects (case-insensitive prefix matching)
        for raw_word in self.WORD_RE.findall(text.lower()):
            clean_w = raw_word.replace("'", "ʼ")
            for prefix, norm_loc in LOCATION_ROOTS.items():
                if clean_w.startswith(prefix):
                    locations.add(f"loc:{norm_loc}")
                    break
            for prefix, norm_obj in EVENT_OBJECTS.items():
                if clean_w.startswith(prefix):
                    objects.add(f"obj:{norm_obj}")
                    break

        # 2. Named entities: acronyms and mid-sentence capitalized words
        for sentence in self.SENTENCE_SPLIT_RE.split(text):
            words = self.WORD_RE.findall(sentence.strip())
            for idx, word in enumerate(words):
                if word in CAP_STOPWORDS:
                    continue
                is_acronym = word.isupper() and len(word) >= 2
                is_mid_sentence_cap = (
                    idx > 0 and word[0].isupper() and len(word) >= 3
                )
                if is_acronym or is_mid_sentence_cap:
                    norm = word.lower().replace("'", "ʼ")[:5]
                    if norm not in CHANNEL_NOISE_PREFIXES and not any(
                        norm.startswith(p) for p in LOCATION_ROOTS
                    ):
                        entities.add(f"ent:{norm}")

        return ExtractedFeatures(
            locations=frozenset(locations),
            entities=frozenset(entities),
            objects=frozenset(objects),
            numbers=frozenset(numbers),
        )

    def extract_tokens(self, text: str) -> set[str]:
        """Extract stem-like content tokens (first 5 chars) excluding stopwords."""
        tokens: set[str] = set()
        for match in self.TOKEN_RE.findall(text.lower()):
            if match not in STOPWORDS:
                tokens.add(match[:5])
        return tokens

    @staticmethod
    def token_jaccard(tokens_a: set[str], tokens_b: set[str]) -> float:
        """Compute Jaccard similarity between two token sets."""
        if not tokens_a or not tokens_b:
            return 0.0
        union = len(tokens_a | tokens_b)
        return len(tokens_a & tokens_b) / union if union else 0.0

    @staticmethod
    def compute_entity_similarity(
        feat_a: ExtractedFeatures,
        feat_b: ExtractedFeatures,
    ) -> tuple[float, bool]:
        """
        Compute entity/location similarity in [0, 1] and detect hard location conflict.
        Returns (similarity_score, has_location_conflict).
        """
        specific_a = {loc for loc in feat_a.locations if loc != "loc:росія"}
        specific_b = {loc for loc in feat_b.locations if loc != "loc:росія"}
        location_conflict = bool(
            specific_a and specific_b and not (specific_a & specific_b)
        )

        markers_a = feat_a.all_markers
        markers_b = feat_b.all_markers
        if not markers_a or not markers_b:
            return 0.0, location_conflict

        union = len(markers_a | markers_b)
        jaccard = len(markers_a & markers_b) / union if union else 0.0

        loc_bonus = 0.25 if (specific_a & specific_b) else 0.0
        ent_bonus = 0.15 if (feat_a.entities & feat_b.entities) else 0.0

        score = min(1.0, jaccard + loc_bonus + ent_bonus)
        return score, location_conflict
