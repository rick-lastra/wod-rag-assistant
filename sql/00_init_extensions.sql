-- Extensiones base para RAG híbrido (vectorial + texto completo) en Fase 2/3
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;
CREATE EXTENSION IF NOT EXISTS unaccent;