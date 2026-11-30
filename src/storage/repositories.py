import logging
from collections import defaultdict
from datetime import date
from typing import Any

import numpy as np
import pandas as pd
from psycopg import sql

from src.models.domain import EventCluster, MessageItem, VerificationResult
from src.nlp.feature_extractor import FeatureExtractor
from src.storage.db import get_connection, init_schema

logger = logging.getLogger(__name__)


class BaseRepository:
    def __init__(self, conn_factory=get_connection) -> None:
        self._get_conn = conn_factory


class MessageRepository(BaseRepository):
    """Data access layer for the `messages` table."""

    @staticmethod
    def _to_numpy(raw_vec: Any) -> np.ndarray:
        if hasattr(raw_vec, "to_numpy"):
            return raw_vec.to_numpy().astype(np.float32)
        return np.asarray(raw_vec, dtype=np.float32)

    def bulk_insert(self, df: pd.DataFrame, embeddings: np.ndarray) -> None:
        """Bulk-load cleaned messages and embeddings into PostgreSQL via binary COPY."""
        columns = (
            "message_id",
            "channel",
            "text",
            "published_at",
            "comments_count",
            "unique_commenters",
            "avg_comment_len",
            "embedding",
        )
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("TRUNCATE TABLE messages CASCADE;")
                with cur.copy(
                    f"COPY messages ({', '.join(columns)}) FROM STDIN WITH (FORMAT BINARY)"
                ) as copy:
                    copy.set_types(
                        [
                            "text",
                            "text",
                            "text",
                            "timestamptz",
                            "int4",
                            "int4",
                            "float4",
                            "vector",
                        ]
                    )
                    for row, emb in zip(
                        df.itertuples(index=False), embeddings
                    ):
                        copy.write_row(
                            (
                                row.message_id,
                                row.channel,
                                row.text,
                                row.published_at.to_pydatetime(),
                                int(row.comments_count),
                                int(row.unique_commenters),
                                float(row.avg_comment_len),
                                emb,
                            )
                        )
            conn.commit()
        logger.info("Inserted %d rows into messages table.", len(df))

    def fetch_chronological_stream(
        self,
        extractor: FeatureExtractor,
    ) -> list[MessageItem]:
        """Load all embedded messages ordered chronologically and attach NLP features."""
        query = """
            SELECT
                message_id,
                channel,
                text,
                published_at::date AS pub_date,
                comments_count,
                unique_commenters,
                avg_comment_len,
                embedding
            FROM messages
            WHERE embedding IS NOT NULL
            ORDER BY published_at ASC, message_id ASC;
        """
        items: list[MessageItem] = []
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query)
                for row in cur:
                    text = row[2]
                    items.append(
                        MessageItem(
                            message_id=row[0],
                            source=row[1],
                            text=text,
                            pub_date=row[3],
                            comments_count=row[4],
                            unique_commenters=row[5],
                            avg_comment_len=row[6],
                            embedding=self._to_numpy(row[7]),
                            tokens=extractor.extract_tokens(text),
                            features=extractor.extract(text),
                        )
                    )
        return items

    def fetch_date_range_lookup(
        self,
        min_date: date,
        max_date: date,
    ) -> dict[
        tuple[str, date], list[tuple[str, np.ndarray, str, int, int, float]]
    ]:
        """Fetch messages indexed by (channel, pub_date) for ground-truth matching."""
        lookup: dict[
            tuple[str, date],
            list[tuple[str, np.ndarray, str, int, int, float]],
        ] = defaultdict(list)

        query = """
            SELECT
                message_id,
                channel,
                published_at::date,
                embedding,
                text,
                comments_count,
                unique_commenters,
                avg_comment_len
            FROM messages
            WHERE published_at::date BETWEEN %s AND %s
              AND embedding IS NOT NULL;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (min_date, max_date))
                for row in cur:
                    lookup[(row[1], row[2])].append(
                        (
                            row[0],
                            self._to_numpy(row[3]),
                            row[4],
                            row[5],
                            row[6],
                            row[7],
                        )
                    )
        return lookup


class EventRepository(BaseRepository):
    """Data access layer for `events` and `event_messages` tables."""

    def recreate_tables(self) -> None:
        """Drop and recreate event tables without touching `messages` embeddings."""
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute("DROP TABLE IF EXISTS event_messages CASCADE;")
                cur.execute("DROP TABLE IF EXISTS events CASCADE;")
            conn.commit()
        init_schema()

    def save_all(
        self,
        evaluated: list[tuple[EventCluster, VerificationResult]],
        min_posts: int = 2,
    ) -> int:
        """Persist multi-post events and member links into PostgreSQL."""
        multi_post = [
            (c, r) for c, r in evaluated if r.posts_count >= min_posts
        ]

        with self._get_conn() as conn:
            with conn.cursor() as cur:
                for cluster, res in multi_post:
                    locations = sorted(
                        loc.removeprefix("loc:")
                        for loc in cluster.aggregated_features.locations
                    )
                    entities = sorted(
                        ent.removeprefix("ent:")
                        for ent in cluster.aggregated_features.entities
                    )[:15]

                    cur.execute(
                        """
                        INSERT INTO events (
                            description, event_date, first_seen_date, last_seen_date,
                            origin_source, locations, entities, embedding,
                            posts_count, unique_channels_count, coherence_score,
                            verification_score, confirmation_status, is_verified
                        )
                        VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                        RETURNING event_id;
                        """,
                        (
                            cluster.description[:1000],
                            cluster.event_date,
                            cluster.first_seen_date,
                            cluster.last_seen_date,
                            cluster.origin_source,
                            locations,
                            entities,
                            cluster.centroid.astype(np.float32),
                            res.posts_count,
                            res.unique_channels_count,
                            res.coherence_score,
                            res.verification_score,
                            res.confirmation_status,
                            res.is_verified,
                        ),
                    )

                    row = cur.fetchone()
                    if row is None:
                        raise RuntimeError(
                            "Failed to retrieve inserted event_id."
                        )
                    event_id = int(row[0])

                    member_rows = [
                        (
                            event_id,
                            m.message.message_id,
                            float(m.similarity_score),
                            m.is_origin,
                        )
                        for m in cluster.members
                    ]
                    cur.executemany(
                        """
                        INSERT INTO event_messages (
                            event_id, message_id, similarity_score, is_origin
                        )
                        VALUES (%s, %s, %s, %s);
                        """,
                        member_rows,
                    )
            conn.commit()

        logger.info(
            "Saved %d multi-post events to PostgreSQL.", len(multi_post)
        )
        return len(multi_post)

    def fetch_message_to_event_map(self) -> dict[str, tuple[int, float, bool]]:
        """Map message_id -> (event_id, verification_score, is_verified)."""
        query = """
            SELECT em.message_id, e.event_id, e.verification_score, e.is_verified
            FROM event_messages em
            JOIN events e ON e.event_id = em.event_id;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query)
                return {
                    row[0]: (int(row[1]), float(row[2]), bool(row[3]))
                    for row in cur
                }

    def list_events(
        self,
        status: str = "confirmed",
        event_date: str | None = None,
        location: str | None = None,
        min_posts: int = 2,
        limit: int = 15,
    ) -> list[tuple]:
        """Retrieve filtered summary rows of detected events."""
        conditions: list[sql.Composable] = [sql.SQL("posts_count >= %s")]
        params: list[object] = [min_posts]

        if status != "all":
            conditions.append(sql.SQL("confirmation_status = %s"))
            params.append(status)
        if event_date:
            conditions.append(sql.SQL("event_date = %s"))
            params.append(event_date)
        if location:
            conditions.append(sql.SQL("%s = ANY(locations)"))
            params.append(location.lower())

        where_clause = sql.SQL(" AND ").join(conditions)
        params.append(limit)

        query = sql.SQL(
            """
            SELECT event_id,
                   event_date,
                   confirmation_status,
                   verification_score,
                   posts_count,
                   unique_channels_count,
                   locations,
                   description
            FROM events
            WHERE {}
            ORDER BY verification_score DESC, unique_channels_count DESC, event_id ASC
                LIMIT %s;
            """
        ).format(where_clause)

        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query, params)
                return cur.fetchall()

    def get_event_with_members(
        self,
        event_id: int,
    ) -> tuple[tuple | None, list[tuple]]:
        """Fetch full event metadata and its ordered chronological member posts."""
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(
                    """
                    SELECT
                        event_id, description, event_date, first_seen_date, last_seen_date,
                        origin_source, locations, entities, posts_count,
                        unique_channels_count, coherence_score, verification_score,
                        confirmation_status, is_verified
                    FROM events
                    WHERE event_id = %s;
                    """,
                    (event_id,),
                )
                event_row = cur.fetchone()
                if not event_row:
                    return None, []

                cur.execute(
                    """
                    SELECT
                        m.message_id, m.channel, m.published_at::date,
                        m.comments_count, m.unique_commenters,
                        em.similarity_score, em.is_origin, m.text
                    FROM event_messages em
                    JOIN messages m ON m.message_id = em.message_id
                    WHERE em.event_id = %s
                    ORDER BY em.is_origin DESC, m.published_at ASC, m.message_id ASC;
                    """,
                    (event_id,),
                )
                members = cur.fetchall()
        return event_row, members

    def search_by_embedding(
        self,
        query_vec: np.ndarray,
        limit: int = 10,
    ) -> list[tuple]:
        """Semantic k-NN search over event centroids using pgvector HNSW index."""
        query = """
            SELECT
                event_id, event_date, confirmation_status, verification_score,
                unique_channels_count, 1 - (embedding <=> %s) AS cosine_sim,
                description
            FROM events
            ORDER BY embedding <=> %s
            LIMIT %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (query_vec, query_vec, limit))
                return cur.fetchall()

    def find_candidates_in_window(
        self,
        vec: np.ndarray,
        min_date: date,
        max_date: date,
        limit: int = 10,
    ) -> list[tuple]:
        """Retrieve top nearest events within a sliding date window."""
        query = """
            SELECT
                event_id, event_date, description, locations, entities,
                unique_channels_count, verification_score,
                1 - (embedding <=> %s) AS emb_sim
            FROM events
            WHERE event_date BETWEEN %s AND %s
            ORDER BY embedding <=> %s
            LIMIT %s;
        """
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (vec, min_date, max_date, vec, limit))
                return cur.fetchall()

    def fetch_events_for_analysis(self, min_posts: int = 2) -> pd.DataFrame:
        """Fetch evaluated multi-post events as a DataFrame for analysis and visualization."""
        query = """
                SELECT event_id, \
                       event_date, \
                       posts_count, \
                       unique_channels_count, \
                       coherence_score, \
                       verification_score, \
                       confirmation_status, \
                       is_verified, \
                       locations
                FROM events
                WHERE posts_count >= %s; \
                """
        columns = [
            "event_id",
            "event_date",
            "posts_count",
            "unique_channels_count",
            "coherence_score",
            "verification_score",
            "confirmation_status",
            "is_verified",
            "locations",
        ]
        with self._get_conn() as conn:
            with conn.cursor() as cur:
                cur.execute(query, (min_posts,))
                rows = cur.fetchall()

        return pd.DataFrame(rows, columns=columns)
