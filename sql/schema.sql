CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS messages (
    message_id TEXT PRIMARY KEY,
    channel TEXT NOT NULL,
    text TEXT NOT NULL,
    published_at TIMESTAMPTZ NOT NULL,
    comments_count INTEGER NOT NULL DEFAULT 0,
    unique_commenters INTEGER NOT NULL DEFAULT 0,
    avg_comment_len REAL NOT NULL DEFAULT 0.0,
    embedding VECTOR(768)
);

CREATE TABLE IF NOT EXISTS events (
    event_id BIGSERIAL PRIMARY KEY,
    description TEXT NOT NULL,
    event_date DATE NOT NULL,
    first_seen_date DATE NOT NULL,
    last_seen_date DATE NOT NULL,
    origin_source TEXT NOT NULL,
    locations TEXT[] NOT NULL DEFAULT '{}',
    entities TEXT[] NOT NULL DEFAULT '{}',
    embedding VECTOR(768) NOT NULL,
    posts_count INTEGER NOT NULL DEFAULT 1,
    unique_channels_count INTEGER NOT NULL DEFAULT 1,
    coherence_score REAL NOT NULL DEFAULT 1.0,
    verification_score REAL NOT NULL DEFAULT 0.0,
    confirmation_status TEXT NOT NULL DEFAULT 'unconfirmed',
    is_verified BOOLEAN NOT NULL DEFAULT FALSE,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS event_messages (
    event_id BIGINT NOT NULL REFERENCES events(event_id) ON DELETE CASCADE,
    message_id TEXT NOT NULL REFERENCES messages(message_id) ON DELETE CASCADE,
    similarity_score REAL NOT NULL,
    is_origin BOOLEAN NOT NULL DEFAULT FALSE,

    PRIMARY KEY (event_id, message_id)
);

CREATE UNIQUE INDEX IF NOT EXISTS idx_event_messages_single_origin
    ON event_messages (event_id)
    WHERE is_origin = TRUE;

CREATE INDEX IF NOT EXISTS idx_messages_published_at
    ON messages (published_at);

CREATE INDEX IF NOT EXISTS idx_messages_channel
    ON messages (channel);

CREATE INDEX IF NOT EXISTS idx_messages_embedding_hnsw
    ON messages USING hnsw (embedding vector_cosine_ops);

CREATE INDEX IF NOT EXISTS idx_events_date
    ON events (event_date);

CREATE INDEX IF NOT EXISTS idx_events_verified
    ON events (is_verified, verification_score DESC);

CREATE INDEX IF NOT EXISTS idx_events_embedding_hnsw
    ON events USING hnsw (embedding vector_cosine_ops);