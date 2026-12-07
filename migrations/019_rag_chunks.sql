-- Knowledge store for retrieval-augmented answers (project facts, amenities, payment plans, ...).
-- Additive: its own schema. Rollback: DROP SCHEMA rag CASCADE;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE SCHEMA IF NOT EXISTS rag;

CREATE TABLE IF NOT EXISTS rag.chunks (
  id            text PRIMARY KEY,                 -- '<location_key>#<chunk_type>#<n>'
  location_key  text NOT NULL,                    -- public.propai_project_details.location_key
  project_name  text NOT NULL,
  master        text,
  area          text,
  developer     text,
  chunk_type    text NOT NULL,                    -- overview | description | amenities | highlights | layouts | payment_plan | service_charges | developer
  text          text NOT NULL,                    -- starts with a context header naming project, area, developer
  source        text NOT NULL,                    -- prop-ai | web
  updated_at    timestamptz NOT NULL DEFAULT now(),
  embedding     vector(1536),                     -- text-embedding-3-small
  tsv           tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);

CREATE INDEX IF NOT EXISTS rag_chunks_embedding_hnsw ON rag.chunks USING hnsw (embedding vector_cosine_ops);
CREATE INDEX IF NOT EXISTS rag_chunks_tsv_gin ON rag.chunks USING gin (tsv);
CREATE INDEX IF NOT EXISTS rag_chunks_location_key ON rag.chunks (location_key);
CREATE INDEX IF NOT EXISTS rag_chunks_area ON rag.chunks (lower(area));
CREATE INDEX IF NOT EXISTS rag_chunks_master ON rag.chunks (lower(master));
