-- CatalogSearch PostgreSQL schema
-- Matches the 12-field product schema from context.md plus query monitoring logs.

CREATE TABLE IF NOT EXISTS products (
    product_id   TEXT PRIMARY KEY,
    title        TEXT NOT NULL,
    description  TEXT NOT NULL,
    brand        TEXT,
    category     TEXT NOT NULL,
    price        NUMERIC,
    specs        JSONB DEFAULT '{}'::jsonb,
    features     TEXT[] DEFAULT '{}',
    image_url    TEXT,
    source_url   TEXT,
    rating       NUMERIC,
    source       TEXT NOT NULL,
    collected_at TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
CREATE INDEX IF NOT EXISTS idx_products_brand ON products(brand);
CREATE INDEX IF NOT EXISTS idx_products_source ON products(source);
CREATE INDEX IF NOT EXISTS idx_products_price ON products(price);

CREATE TABLE IF NOT EXISTS query_logs (
    id             BIGSERIAL PRIMARY KEY,
    session_id     TEXT NOT NULL,
    query          TEXT NOT NULL,
    intent         TEXT NOT NULL,
    confidence     DOUBLE PRECISION NOT NULL,
    route          TEXT NOT NULL,
    latency_ms     DOUBLE PRECISION NOT NULL,
    low_confidence BOOLEAN NOT NULL DEFAULT FALSE,
    created_at     TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_query_logs_created_at ON query_logs(created_at);
CREATE INDEX IF NOT EXISTS idx_query_logs_intent ON query_logs(intent);
